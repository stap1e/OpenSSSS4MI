#!/usr/bin/env bash
# Pure FixMatch. Modes: pilot (default), baseline, forks, smoke, offline,
# historical, single ARM, full ARM SEED, status. From the SemiGen root.
set -euo pipefail
cd "$(dirname "$0")/../.."
PREFERRED=${1:-6}
MODE=${2:-pilot}
PY=python
CK=${OPENSSSS_CKPT:-$PWD/checkpoints}/FixMatch_patch_v2
OUT="$PWD/results/fixmatch_patch_v2"
LOG="$OUT/logs"
mkdir -p "$LOG" "$CK"
export TMPDIR="${TMPDIR:-/tmp}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
summary(){
    CUDA_VISIBLE_DEVICES="" "$PY" semi/experiments/summarize_fixmatch_detox.py --ckpt-root "$CK" --out "$OUT"
}
if [[ $MODE == status ]]; then
    summary
    cat "$OUT/SUMMARY.md"
    tail -6 "$LOG/queue.log" 2>/dev/null || true
    exit 0
fi
[[ $PREFERRED =~ ^[1-7]$ ]] || { echo 'Choose a physical GPU 1-7. GPU 0 is excluded.'; exit 2; }
exec 9>"$OUT/pipeline.lock"
flock -n 9 || { echo 'FixMatch patch queue is already running.'; exit 1; }
GPU=""
idle(){
    local x procs
    x=$(nvidia-smi -i "$1" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
    [[ $x =~ ^([0-9]+),[[:space:]]*([0-9]+)$ ]] || return 1
    (( BASH_REMATCH[1] < 512 && BASH_REMATCH[2] < 5 )) || return 1
    procs=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    [[ -z $procs ]]
}
acquire(){
    local g
    echo "[$(date -Is)] waiting for an idle GPU for $1 (preferred $PREFERRED)"
    while true; do
        for g in "$PREFERRED" 6 7 1 2 3 4 5; do
            idle "$g" || continue
            exec 8>"$OUT/gpu-$g.lock"
            if flock -n 8; then
                sleep 12
                if idle "$g"; then
                    GPU=$g
                    FM_ASSIGNED_UUID=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)
                    [[ $FM_ASSIGNED_UUID == GPU-* ]] || exit 2
                    export FM_ASSIGNED_UUID
                    export CUDA_VISIBLE_DEVICES="$FM_ASSIGNED_UUID"
                    echo "[$(date -Is)] GPU $GPU idle, starting $1"
                    return
                fi
            fi
            exec 8>&-
        done
        sleep 60
    done
}
release(){
    exec 8>&-
    echo "[$(date -Is)] finished $1 on GPU $GPU"
}
flags(){
    local wide=(--detox_wide_gate --detox_tau_lo 0.75 --detox_tau_hi 0.95)
    local m2=(--detox_bnd_mode soft_clip --detox_bnd_radius 1 --detox_bnd_temp 1.5)
    local m3=(--detox_far_bg_mode adaptive --detox_far_bg_radius 4)
    OPT=()
    case "$1" in
        control) ;;
        wide) OPT=("${wide[@]}");;
        m1_ts|m1_tt_shift) OPT=("${wide[@]}" --detox_disagree_mode "${1#m1_}");;
        m2) OPT=("${m2[@]}");;
        soft) OPT=(--detox_bnd_mode soft);;
        clip) OPT=(--detox_bnd_mode grad_clip);;
        m3) OPT=("${m3[@]}");;
        bg_fixed) OPT=(--detox_far_bg_mode fixed --detox_far_bg_weight 0.35);;
        combo_ts|combo_tt_shift) OPT=("${wide[@]}" --detox_disagree_mode "${1#combo_}" "${m2[@]}" "${m3[@]}");;
        fixed) OPT=("${wide[@]}" --detox_disagree_mode tt_shift --no-detox_adaptive_js "${m2[@]}" --no-detox_adaptive_clip --detox_far_bg_mode fixed);;
        *) echo "Unknown arm $1" >&2; exit 2;;
    esac
}
basepath(){
    echo "$CK/FixMatch_detox/Ep75bs4_flare22_seed${1}_label10/thresh0.95_${2}"
}
train(){
    local arm=$1 exp=$2 seed=$3 dest=$4
    shift 4
    flags "$arm"
    local run
    run=$(basepath "$seed" "$exp")
    if [[ -s "$run/latest.pth" && -s "$run/experiment_summary.json" ]] && grep -q '"status": "completed"' "$run/experiment_summary.json"; then
        echo "[skip] $exp completed"; return
    fi
    acquire "$exp"
    "$PY" semi/FixMatch_detox.py --cli_dataset FLARE10 --seed "$seed" --device "cuda:$GPU" \
        --checkpoint_path "$dest" --exp "$exp" --val_start_frac 0 --val_every 2 --loss_u_weight 1.0 \
        "${OPT[@]}" "$@" 2>&1 | tee -a "$LOG/$exp.log"
    release "$exp"
    summary
}
smoke(){
    local dir
    dir=$(mktemp -d "$TMPDIR/fm_patch_check.XXXXXXXX")
    echo "smoke directory $dir"
    train combo_tt_shift "smoke_${dir##*.}" 2026 "$dir" --max_epochs 1 --max_iterations 12 --patch_log_every 1 --no-compute_hd95
    "$PY" - "$dir" <<'PY'
import csv, math, sys
from pathlib import Path
p=next(Path(sys.argv[1]).rglob('patch_fits.csv'))
rows=list(csv.DictReader(p.open()))
assert len(rows)==48
for key in ['alpha','beta','gamma','mass']:
    xs=[float(r[key]) for r in rows]
    assert all(map(math.isfinite,xs))
    print('smoke',key,min(xs),max(xs))
    if key=='alpha':
        assert min(xs)>=.25 and max(xs)<=.50
PY
}
B0=B0_fixmatch_s2026_lu1.0
BASE=$(basepath 2026 "$B0")
baseline(){
    train control "$B0" 2026 "$CK" --save_fork_epochs 10,34,52
    for e in 10 34 52; do test -s "$BASE/fork_ep$e.pth"; done
}
offline(){
    local dest="$OUT" extra=()
    if [[ $MODE == historical ]]; then
        dest="$OUT/legacy"; extra=(--allow-historical)
    else
        [[ -f "$BASE/fork_ep34.pth" ]] || { echo 'Run baseline first'; exit 2; }
    fi
    acquire offline
    "$PY" semi/experiments/eval_fixmatch_detox_offline.py --device "cuda:$GPU" --ckpt-root "$CK" --out "$dest" "${extra[@]}" 2>&1 | tee -a "$LOG/offline.log"
    release offline
    summary
}
fork_arm(){
    [[ -f "$BASE/fork_ep34.pth" ]] || { echo 'Missing pure FixMatch fork_ep34.pth'; exit 2; }
    train "$1" "F_s2026_$1" 2026 "$CK" --init_checkpoint "$BASE/fork_ep34.pth" --fork_continue --max_epochs 45
}
forks(){
    for arm in control wide m1_ts m1_tt_shift m2 m3 bg_fixed fixed combo_ts combo_tt_shift; do
        fork_arm "$arm"
    done
}
case "$MODE" in
    pilot) smoke; baseline; offline; forks;;
    baseline) baseline;;
    smoke) smoke;;
    offline|historical) offline;;
    forks) forks;;
    single) fork_arm "${3:?arm required}";;
    full) arm=${3:?arm required}; seed=${4:-2026}; [[ $seed =~ ^[0-9]+$ ]] || exit 2
          if [[ $arm == control && $seed == 2026 ]]; then baseline
          else train "$arm" "Full_s${seed}_$arm" "$seed" "$CK"; fi;;
    *) echo "Unknown mode $MODE" >&2; exit 2;;
esac
echo "[$(date -Is)] $MODE completed"
