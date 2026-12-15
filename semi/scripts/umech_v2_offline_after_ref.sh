#!/usr/bin/env bash
# umech_v2_offline_after_ref.sh — offline passes of Research Task V2 on ONE GPU
# that is held free for them (default: GPU 0, whose dispatcher worker was stopped
# on purpose while the reference run finished). Zero training. Waits until the
# reference run has written its summary, then runs, in this order:
#   1. the counterfactual gradient probe, pass 2 (reference 10 / 34 / 52 / 74 with
#      optimiser state, two historical snapshots; batch size 4 = training size; G0-G6)
#   2. U7-Q (validation set as a simulated unlabelled set): quality, calibration,
#      boundary / interior, natural / oracle / corrupted gradients
#   3. final-checkpoint quality + HD95 of the reference
#   4. representation analysis of the reference
# and finally restarts the dispatcher worker of that GPU (the training queue).
#
# Only GPUs 0 1 2 may be named here; 5 / 6 carry the production chains.
#
#   bash semi/scripts/umech_v2_offline_after_ref.sh [GPU] [RESTART_WORKER: 0|1]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU="${1:-0}"
RESTART="${2:-1}"
case "${GPU}" in 5|6) echo "REFUSED: GPU ${GPU} carries a production chain." >&2; exit 2 ;; esac
case "${GPU}" in ''|*[!0-9]*) echo "REFUSED: not a GPU index: ${GPU}" >&2; exit 2 ;; esac
PY=python
OUT="$ROOT/results/u_gain_mechanisms_v2"
LOG="$OUT/logs/offline_gpu${GPU}.log"
REF="${OPENSSSS_CKPT:-$PWD/checkpoints}/U_gain_mechanisms/train_u_mech/Ep75bs4_flare22_seed2026_label10/thresh0.95_um_FLARE10_s2026_donor_hi"
HIST="${OPENSSSS_CKPT:-$PWD/checkpoints}/TM_Mechanism_V2/train_u_gain/Ep75bs4_flare22_seed2026_label10/thresh0.95_ug_FLARE10_s2026_lu1.0"
cd "$ROOT"
mkdir -p "$OUT/logs" "$OUT/offline"

echo "[$(date -u '+%F %T')] waiting for the reference run to complete" | tee -a "$LOG"
until "${PY}" - "$REF" <<'PYEOF'
import json, os, sys
p = os.path.join(sys.argv[1], 'experiment_summary.json')
try:
    s = json.load(open(p))
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if s.get('status') == 'completed' else 1)
PYEOF
do sleep 30; done
# the training process must have released the GPU
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU}" | head -n 1)" -lt 1500 ]; do
  echo "[$(date -u '+%F %T')] GPU ${GPU} still in use" | tee -a "$LOG"; sleep 20
done
echo "[$(date -u '+%F %T')] reference complete; GPU ${GPU} free" | tee -a "$LOG"
for f in fork_ep10.pth fork_ep34.pth fork_ep52.pth latest.pth; do
  [ -f "$REF/$f" ] || { echo "missing $REF/$f" | tee -a "$LOG"; }
done
# keep the first probe pass (batch size 2, two reference checkpoints) for the record
if [ -f "$OUT/offline/probe_summary.csv" ] && [ ! -d "$OUT/offline/probe_pass1" ]; then
  mkdir -p "$OUT/offline/probe_pass1"
  cp "$OUT"/offline/probe_*.csv "$OUT"/offline/probe_meta.json "$OUT/offline/probe_pass1/"
fi
export SEMIORGAN_CACHE_GB=20 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TMPDIR=/tmp; mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES="${GPU}"

# The return code of a step is read BEFORE anything else runs: inside an
# echo "... $(date) ... rc=$?" the command substitution resets $? to 0 (that
# logged rc=0 for a step that had crashed on 2026-12-09). A failed step makes the
# script exit non-zero before the worker restart, and its output must not be used.
FAILED=""
step() {                       # step "<label>" <command ...>
  local label="$1"; shift
  "$@" >> "$LOG" 2>&1
  local rc=$?
  echo "[$(date -u '+%F %T')] ${label} rc=${rc}" | tee -a "$LOG"
  [ "${rc}" -eq 0 ] || FAILED="${FAILED} ${label}"
}

echo "[$(date -u '+%F %T')] 1/4 probe pass 2" | tee -a "$LOG"
step "probe" "$PY" semi/experiments/umech_v2_probe.py --device "cuda:${GPU}" --batches 12 --bs 4 --mem-gb 14 \
  --epochs early=fork_ep10.pth,middle=fork_ep34.pth,late=fork_ep52.pth,final=latest.pth \
  --hist hist20=ep20_m0.823_ema0.828.pth,hist60=ep60_m0.850_ema0.854.pth

echo "[$(date -u '+%F %T')] 2/4 U7-Q" | tee -a "$LOG"
step "U7-Q" "$PY" semi/experiments/umech_v2_quality.py --device "cuda:${GPU}" --mem-gb 14 --crops 12 \
  --epochs early10=fork_ep10.pth,middle34=fork_ep34.pth,late52=fork_ep52.pth,final74=latest.pth \
  --hist hist20=ep20_m0.823_ema0.828.pth,hist60=ep60_m0.850_ema0.854.pth

echo "[$(date -u '+%F %T')] 3/4 final quality of REF" | tee -a "$LOG"
# Whole-volume inference materialises the full score map (2.14 GiB): a 3 GB cap
# is too small (out of memory on the first volume); 4.5 GB works next to one
# training run, 14 GB on a free GPU.
step "final quality" "$PY" semi/experiments/umech_v2_quality.py --device "cuda:${GPU}" --mem-gb 14 --arms REF

echo "[$(date -u '+%F %T')] 4/4 representation of REF" | tee -a "$LOG"
step "representation" "$PY" semi/experiments/umech_v2_representation.py --device "cuda:${GPU}" --crops 8 --arms REF

if [ -n "${FAILED}" ]; then
  echo "[$(date -u '+%F %T')] FAILED steps:${FAILED} - the outputs of these steps are not to be used" | tee -a "$LOG"
  exit 1
fi

if [ "${RESTART}" = "1" ]; then
  n=0
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU}" | head -n 1)" -lt 1500 ] || [ "$n" -ge 20 ]; do
    n=$((n + 1)); sleep 15
  done
  echo "[$(date -u '+%F %T')] restarting the dispatcher worker of GPU ${GPU}" | tee -a "$LOG"
  bash semi/scripts/run_umech_v2.sh "${GPU}" >> "$LOG" 2>&1
fi
echo "[$(date -u '+%F %T')] done" | tee -a "$LOG"
