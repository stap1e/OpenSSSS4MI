#!/usr/bin/env bash
# Paired launcher for the classification-head study on FixMatch, using semi/FixMatchSCD.py.
# Stage-1 arms of docs/SCD_HEAD_STAGE1_EXPERIMENTS.md (`--arms` takes the ID or the name):
#   A0  linear         w_c^T f_i + b_c                          control, identical to semi/FixMatch.py
#   A1  w_norm_linear  (w_c / |w_c|)^T f_i + b_c                class-weight norm removed
#   A2  scd_fixed      s * (w_c^T f_i) / (|w_c| |f_i|), s > 0    s frozen at --scale
#   A3  scd            same head, s learned
#
# One run per (arm, seed, threshold). For one seed all arms start from the same weights;
# only the head differs. Without --thresholds every run uses the dataset YAML's conf_thresh
# (the fixed-threshold comparison); with it, each threshold gets its own run directory
# (the acceptance-rate sweep). Runs are resumable (latest.pth) and a finished run is skipped.

set -euo pipefail

for _d in /var/tmp /tmp; do
    mkdir -p "$_d" 2>/dev/null || continue
    if [[ -d "$_d" && -w "$_d" ]]; then
        export TMPDIR="$_d" TEMP="$_d" TMP="$_d"
        break
    fi
done
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
METHOD="FixMatchSCD"

# ---- Defaults ----
DATASET="FLARE10"
SEEDS_CSV="2026"
ARMS_CSV="A0,A1,A2,A3"
THRESHOLDS_CSV=""
SCALE_INIT="8"
PROTOCOL="fast"
LAMBDA_U="1.0"
GPUS_SPEC="auto"
CHECKPOINT_PATH="./checkpoints/SCD_Head"
BASE_DIR=""
MIN_FREE_MEM_MB=16000
MAX_GPU_UTIL=15
POLL_INTERVAL_SEC=5
DRY_RUN=0
ALLOW_CPU=0
PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRA_ARGS=()

usage() {
    cat <<'USAGE'
Usage: bash scripts/run_scd_head_ablation.sh [OPTIONS] [-- EXTRA_PYTHON_ARGS...]

Options:
  --gpus SPEC              "auto" (default) to pick idle GPUs via nvidia-smi, or
                           comma-separated GPU indices (e.g. "0,1", "5").
  --dataset NAME           Dataset preset in utils/datasets.py (default: FLARE10).
  --seeds LIST             Comma-separated seeds; every arm runs once per seed
                           (default: 2026).
  --arms LIST              Comma-separated arms: IDs A0..A3 or names linear,
                           w_norm_linear, scd_fixed, scd (default: A0,A1,A2,A3).
  --thresholds LIST        Comma-separated conf_thresh values in (0, 1], or "yaml" for the
                           dataset YAML's own threshold. Each value runs every arm once
                           (--conf_thresh of the entry) and gets its own run directory.
                           Empty (default) runs every arm once, at the YAML threshold: the
                           fixed-threshold comparison. Used for the acceptance-rate sweep.
  --scale VALUE            Starting scale s for A2 / A3 (default: 8). Keep it low enough
                           that the random initial head clears no voxel at conf_thresh.
  --protocol NAME          reference or fast (default: fast). Use one protocol for all
                           arms of a comparison.
  --lambda-u VALUE         --loss_u_weight passed to every run (default: 1.0).
  --checkpoint-path DIR    Root output directory for checkpoints/logs/summaries
                           (default: ./checkpoints/SCD_Head).
  --base-dir DIR           Optional dataset root directory override (--base_dir).
  --min-free-mem MB        Min free memory (MiB) when --gpus auto (default: 16000).
  --max-util PCT           Max GPU utilization (%) when --gpus auto (default: 15).
  --python BIN             Python executable (default: $PYTHON_BIN or python).
  --allow-cpu              Skip the check that the Python environment can use CUDA.
  --dry-run                Print selected GPUs and commands without running.
  -h, --help               Show this help.

Examples:
  # Stage 1: A0..A3 at the YAML threshold (0.95 on FLARE10), seed 2026, on an idle GPU
  bash scripts/run_scd_head_ablation.sh

  # Stage 1 on three seeds, queued on GPUs 5 and 6
  bash scripts/run_scd_head_ablation.sh --gpus 5,6 --seeds 2026,1024,2027

  # Stage 2: acceptance-rate sweep. A0 and A3 at four more thresholds; the YAML-threshold
  # runs of stage 1 are reused. Then: python scripts/scd_acceptance_match.py
  bash scripts/run_scd_head_ablation.sh --arms A0,A3 --thresholds 0.8,0.9,0.98,0.99

  # One arm with a fixed scale of 16
  bash scripts/run_scd_head_ablation.sh --arms A2 --scale 16
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)            GPUS_SPEC="$2"; shift 2 ;;
        --dataset)         DATASET="$2"; shift 2 ;;
        --seeds)           SEEDS_CSV="$2"; shift 2 ;;
        --arms)            ARMS_CSV="$2"; shift 2 ;;
        --thresholds)      THRESHOLDS_CSV="$2"; shift 2 ;;
        --scale)           SCALE_INIT="$2"; shift 2 ;;
        --protocol)        PROTOCOL="$2"; shift 2 ;;
        --lambda-u)        LAMBDA_U="$2"; shift 2 ;;
        --checkpoint-path) CHECKPOINT_PATH="$2"; shift 2 ;;
        --base-dir)        BASE_DIR="$2"; shift 2 ;;
        --min-free-mem)    MIN_FREE_MEM_MB="$2"; shift 2 ;;
        --max-util)        MAX_GPU_UTIL="$2"; shift 2 ;;
        --python)          PYTHON_BIN="$2"; shift 2 ;;
        --allow-cpu)       ALLOW_CPU=1; shift ;;
        --dry-run)         DRY_RUN=1; shift ;;
        --)                shift; EXTRA_ARGS+=("$@"); break ;;
        -h|--help)         usage; exit 0 ;;
        *)                 echo "[Error] Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

[[ -f "${PROJECT_ROOT}/semi/${METHOD}.py" ]] || { echo "[Error] semi/${METHOD}.py not found." >&2; exit 1; }
[[ "${PROTOCOL}" == "reference" || "${PROTOCOL}" == "fast" ]] || { echo "[Error] --protocol must be reference or fast." >&2; exit 1; }

# Comma-separated list -> one trimmed, non-empty item per line (nothing for an empty list).
csv_list() {
    local x out=() IFS=','
    read -r -a _parts <<< "$1"
    for x in "${_parts[@]}"; do x="${x// /}"; [[ -n "$x" ]] && out+=("$x"); done
    if (( ${#out[@]} )); then printf '%s\n' "${out[@]}"; fi
}

# %g prints the way the entry's default --exp does: 0.95 -> 0.95, 1.0 -> 1, 16.0 -> 16.
g_tag() { awk -v x="$1" 'BEGIN{ printf "%g", x }'; }

# Canonical head name of an arm: IDs A0..A3 (any case) or the name itself.
canonical_arm() {
    case "$(tr '[:lower:]' '[:upper:]' <<< "$1")" in
        A0) echo "linear" ;;
        A1) echo "w_norm_linear" ;;
        A2) echo "scd_fixed" ;;
        A3) echo "scd" ;;
        LINEAR|W_NORM_LINEAR|SCD_FIXED|SCD) tr '[:upper:]' '[:lower:]' <<< "$1" ;;
        *) echo "" ;;
    esac
}

mapfile -t ARMS < <(csv_list "${ARMS_CSV}")
mapfile -t SEEDS < <(csv_list "${SEEDS_CSV}")
THRESHOLDS=()
mapfile -t THRESHOLDS < <(csv_list "${THRESHOLDS_CSV}")   # stays empty without --thresholds
(( ${#ARMS[@]} > 0 && ${#SEEDS[@]} > 0 )) || { echo "[Error] Empty --arms or --seeds." >&2; exit 1; }
for i in "${!ARMS[@]}"; do
    name="$(canonical_arm "${ARMS[$i]}")"
    [[ -n "${name}" ]] || { echo "[Error] Unknown arm '${ARMS[$i]}'. Choose A0..A3 (linear, w_norm_linear, scd_fixed, scd)." >&2; exit 1; }
    ARMS[$i]="${name}"
done
for seed in "${SEEDS[@]}"; do
    [[ "${seed}" =~ ^[0-9]+$ ]] || { echo "[Error] Seed '${seed}' is not an integer." >&2; exit 1; }
done
# A threshold entry is a number in (0, 1] or "yaml" (the dataset YAML's own threshold).
for i in "${!THRESHOLDS[@]}"; do
    value="${THRESHOLDS[$i]}"
    if [[ "$(tr '[:upper:]' '[:lower:]' <<< "${value}")" == "yaml" ]]; then
        THRESHOLDS[$i]=""
        continue
    fi
    awk -v x="${value}" 'BEGIN{ if (x !~ /^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/ || x + 0 <= 0 || x + 0 > 1) exit 1 }' \
        || { echo "[Error] Threshold '${value}' must be a number in (0, 1] or \"yaml\"." >&2; exit 1; }
    THRESHOLDS[$i]="$(g_tag "${value}")"
done

SCALE_TAG="$(g_tag "${SCALE_INIT}")"
# "" without --thresholds, else e.g. yaml-0.8-0.9-0.95 ("yaml" for the YAML's own threshold).
THRESH_TAG=""
if (( ${#THRESHOLDS[@]} )); then
    for thresh in "${THRESHOLDS[@]}"; do THRESH_TAG="${THRESH_TAG:+${THRESH_TAG}-}${thresh:-yaml}"; done
fi
SEED_TAG="$(IFS='-'; echo "${SEEDS[*]}")"

# Same rule as the entry's default --exp (semi/FixMatchSCD.py: default_exp).
exp_name_for() {
    local arm="$1" seed="$2" thresh="${3:-}" tags="${arm}"
    [[ "${arm}" == "scd" || "${arm}" == "scd_fixed" ]] && tags="${tags}_s${SCALE_TAG}"
    [[ -n "${thresh}" ]] && tags="${tags}_t${thresh}"
    echo "${METHOD}_${tags}_${DATASET}_seed${seed}"
}

# Tasks in launch order: seed, then threshold, with every arm of that seed and threshold
# next to each other. A task is "arm:seed:thresh"; an empty thresh means the YAML's value.
TASKS=()
for seed in "${SEEDS[@]}"; do
    if (( ${#THRESHOLDS[@]} == 0 )); then
        for arm in "${ARMS[@]}"; do TASKS+=("${arm}:${seed}:"); done
    else
        for thresh in "${THRESHOLDS[@]}"; do
            for arm in "${ARMS[@]}"; do TASKS+=("${arm}:${seed}:${thresh}"); done
        done
    fi
done

beijing_now() { TZ="Asia/Shanghai" date '+%Y-%m-%d %H:%M:%S'; }

numa_prefix_for_gpu() {
    local gpu_digit="${1//[^0-9]/}"
    local node="" cpus=""
    case "${gpu_digit}" in
        0|1|2|3) node=0; cpus="0-31,64-95" ;;
        4|5|6|7) node=1; cpus="32-63,96-127" ;;
    esac
    if [[ -n "${node}" ]]; then
        if command -v numactl >/dev/null 2>&1; then
            echo "numactl --cpunodebind=${node} --membind=${node}"
        elif command -v taskset >/dev/null 2>&1; then
            echo "taskset -c ${cpus}"
        fi
    fi
}

# ---- GPU selection ----
SELECTED_GPUS=()
if [[ "${GPUS_SPEC}" == "auto" ]]; then
    command -v nvidia-smi >/dev/null 2>&1 || { echo "[Error] nvidia-smi not found. Pass --gpus <ids>." >&2; exit 1; }
    while IFS=',' read -r idx free_mb util; do
        idx="${idx// /}"; free_mb="${free_mb// /}"; util="${util// /}"
        [[ "${idx}" =~ ^[0-9]+$ && "${free_mb}" =~ ^[0-9]+$ && "${util}" =~ ^[0-9]+$ ]] || continue
        if (( free_mb >= MIN_FREE_MEM_MB && util <= MAX_GPU_UTIL )); then
            SELECTED_GPUS+=("${idx}")
        fi
    done < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
    if (( ${#SELECTED_GPUS[@]} > ${#TASKS[@]} )); then
        SELECTED_GPUS=("${SELECTED_GPUS[@]:0:${#TASKS[@]}}")
    fi
else
    mapfile -t SELECTED_GPUS < <(csv_list "${GPUS_SPEC}" | sed 's/[^0-9]//g')
fi
if (( ${#SELECTED_GPUS[@]} == 0 )); then
    echo "[Error] No eligible GPUs (spec=${GPUS_SPEC}, need free >= ${MIN_FREE_MEM_MB} MiB and util <= ${MAX_GPU_UTIL}%)." >&2
    exit 1
fi

LOG_DIR="${CHECKPOINT_PATH}/ablation_logs"
SUMMARY_DIR="${CHECKPOINT_PATH}/summaries"
REPORT_PATH="${CHECKPOINT_PATH}/scd_head_${DATASET}_seeds${SEED_TAG}_thresh${THRESH_TAG:-yaml}.md"

echo "============================================================"
echo "Classification-head paired launcher (semi/${METHOD}.py)"
echo "Time (Beijing)  : $(beijing_now)"
echo "Dataset         : ${DATASET}   protocol=${PROTOCOL}   lambda_u=${LAMBDA_U}   scale=${SCALE_TAG}"
echo "Thresholds      : ${THRESH_TAG:-<dataset YAML>}"
echo "Arms x seeds    : ${ARMS[*]} x ${SEEDS[*]}  (${#TASKS[@]} runs)"
echo "Selected GPUs   : ${SELECTED_GPUS[*]} (concurrency=${#SELECTED_GPUS[@]})"
echo "Checkpoint root : ${CHECKPOINT_PATH}"
echo "Report          : ${REPORT_PATH}"
echo "TMPDIR          : ${TMPDIR:-default}"
echo "Dry run         : ${DRY_RUN}"
echo "============================================================"

build_cmd() {
    # Fills the array CMD for one run; print with ${CMD[*]}, run with "${CMD[@]}".
    local arm="$1" seed="$2" thresh="${3:-}"
    local exp_name; exp_name="$(exp_name_for "${arm}" "${seed}" "${thresh}")"
    CMD=(
        "${PYTHON_BIN}" -u "${PROJECT_ROOT}/semi/${METHOD}.py"
        --cli_dataset "${DATASET}"
        --head "${arm}"
        --scd_scale_init "${SCALE_TAG}"
        --protocol "${PROTOCOL}"
        --loss_u_weight "${LAMBDA_U}"
        --seed "${seed}"
        --device "cuda:0"
        --exp "${exp_name}"
        --checkpoint_path "${CHECKPOINT_PATH}"
        --summary_file "${SUMMARY_DIR}/${exp_name}.json"
    )
    # `if` rather than `cond && ...`: a false last test would make the function return
    # non-zero, and `set -e` would end the script without a message.
    if [[ -n "${thresh}" ]]; then CMD+=(--conf_thresh "${thresh}"); fi
    if [[ -n "${BASE_DIR}" ]]; then CMD+=(--base_dir "${BASE_DIR}"); fi
    if (( ${#EXTRA_ARGS[@]} > 0 )); then CMD+=("${EXTRA_ARGS[@]}"); fi
}

is_completed() {
    "${PYTHON_BIN}" - "$1" <<'PY'
import json, sys
try:
    with open(sys.argv[1], encoding='utf-8') as f:
        d = json.load(f)
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if d.get('epochs_completed', 0) >= d.get('total_epochs', 1) else 1)
PY
}

if (( DRY_RUN == 1 )); then
    for i in "${!TASKS[@]}"; do
        IFS=':' read -r arm seed thresh <<< "${TASKS[$i]}"
        gpu="${SELECTED_GPUS[$(( i % ${#SELECTED_GPUS[@]} ))]}"
        summary_file="${SUMMARY_DIR}/$(exp_name_for "${arm}" "${seed}" "${thresh}").json"
        echo "[DRY-RUN] Task #$((i+1)) ${arm} seed=${seed} thresh=${thresh:-<yaml>} -> GPU ${gpu}"
        if is_completed "${summary_file}"; then echo "  SKIP (already completed)"; else
            build_cmd "${arm}" "${seed}" "${thresh}"
            echo "  CUDA_VISIBLE_DEVICES=${gpu} $(numa_prefix_for_gpu "${gpu}") $(printf '%q ' "${CMD[@]}")"
        fi
    done
    exit 0
fi

# The shared loop silently falls back to CPU when torch has no CUDA build.
if (( ALLOW_CPU == 0 )); then
    if ! "${PYTHON_BIN}" -c "import torch, torchvision; raise SystemExit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
        echo "[Error] '${PYTHON_BIN}' cannot use CUDA (or lacks torch/torchvision)." >&2
        echo "        Pass --python <training env>, e.g. --python /home/hongyu/miniconda3/envs/new/bin/python" >&2
        exit 1
    fi
fi

mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}"

# ---- Dynamic GPU worker pool ----
NUM_SLOTS=${#SELECTED_GPUS[@]}
SLOT_PID=()
SLOT_KEY=()
SLOT_LOG=()
for (( s=0; s<NUM_SLOTS; s++ )); do
    SLOT_PID[$s]=""
    SLOT_KEY[$s]=""
    SLOT_LOG[$s]=""
done
COMPLETED=()
SKIPPED=()
FAILED=()

cleanup() {
    echo ""
    echo "[Signal] Stopping running tasks..."
    for (( s=0; s<NUM_SLOTS; s++ )); do
        if [[ -n "${SLOT_PID[$s]}" ]] && kill -0 "${SLOT_PID[$s]}" 2>/dev/null; then
            kill -TERM "${SLOT_PID[$s]}" 2>/dev/null || true
        fi
    done
    wait 2>/dev/null || true
    exit 130
}
trap cleanup INT TERM

launch_task() {
    local slot="$1" task="$2"
    local arm seed thresh key
    IFS=':' read -r arm seed thresh <<< "${task}"
    key="${arm}:seed${seed}${thresh:+:t${thresh}}"
    local gpu="${SELECTED_GPUS[$slot]}"
    local exp_name; exp_name="$(exp_name_for "${arm}" "${seed}" "${thresh}")"
    local summary_file="${SUMMARY_DIR}/${exp_name}.json"
    local log_file="${LOG_DIR}/${exp_name}.log"
    local numa_prefix; numa_prefix="$(numa_prefix_for_gpu "${gpu}")"

    if is_completed "${summary_file}"; then
        echo "[$(beijing_now)] SKIP  ${key}: already completed"
        SKIPPED+=("${key}")
        return
    fi
    build_cmd "${arm}" "${seed}" "${thresh}"
    echo "[$(beijing_now)] LAUNCH ${key} on GPU ${gpu} -> ${log_file}"
    if (( NUM_SLOTS == 1 )); then
        set +e
        if [[ -n "${numa_prefix}" ]]; then
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" ${numa_prefix} "${CMD[@]}" ) 2>&1 | tee -a "${log_file}"
        else
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" "${CMD[@]}" ) 2>&1 | tee -a "${log_file}"
        fi
        rc=${PIPESTATUS[0]}
        set -e
        if (( rc == 0 )); then COMPLETED+=("${key}"); else FAILED+=("${key}(rc=${rc})"); fi
    else
        if [[ -n "${numa_prefix}" ]]; then
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" ${numa_prefix} "${CMD[@]}" ) > "${log_file}" 2>&1 &
        else
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" "${CMD[@]}" ) > "${log_file}" 2>&1 &
        fi
        SLOT_PID[$slot]=$!
        SLOT_KEY[$slot]="${key}"
        SLOT_LOG[$slot]="${log_file}"
    fi
}

if (( NUM_SLOTS == 1 )); then
    for task in "${TASKS[@]}"; do
        launch_task 0 "${task}"
    done
else
    next_idx=0
    running=0
    total=${#TASKS[@]}
    while (( next_idx < total || running > 0 )); do
        for (( s=0; s<NUM_SLOTS; s++ )); do
            pid="${SLOT_PID[$s]}"
            if [[ -n "${pid}" ]] && ! kill -0 "${pid}" 2>/dev/null; then
                set +e; wait "${pid}"; rc=$?; set -e
                key="${SLOT_KEY[$s]}"
                if (( rc == 0 )); then COMPLETED+=("${key}"); else FAILED+=("${key}(rc=${rc})"); fi
                SLOT_PID[$s]=""; SLOT_KEY[$s]=""; SLOT_LOG[$s]=""
                running=$(( running - 1 ))
            fi
        done
        for (( s=0; s<NUM_SLOTS; s++ )); do
            if (( next_idx >= total )); then break; fi
            if [[ -z "${SLOT_PID[$s]}" ]]; then
                launch_task "${s}" "${TASKS[$next_idx]}"
                next_idx=$(( next_idx + 1 ))
                if [[ -n "${SLOT_PID[$s]}" ]]; then running=$(( running + 1 )); fi
            fi
        done
        if (( running > 0 )); then sleep "${POLL_INTERVAL_SEC}"; fi
    done
fi

# ---- Comparison report ----
"${PYTHON_BIN}" - "${SUMMARY_DIR}" "${REPORT_PATH}" "${DATASET}" "$(IFS=','; echo "${ARMS[*]}")" "${SEEDS_CSV}" "${SCALE_TAG}" "${THRESH_TAG}" <<'PYEOF'
import json
import os
import statistics
import sys

summary_dir, report_path, dataset, arms_csv, seeds_csv, scale, thresh_tag = sys.argv[1:8]
arms = [a.strip() for a in arms_csv.split(',') if a.strip()]
seeds = [s.strip() for s in seeds_csv.split(',') if s.strip()]
thresholds = ['' if t == 'yaml' else t for t in thresh_tag.split('-')] if thresh_tag else ['']
IDS = {'linear': 'A0', 'w_norm_linear': 'A1', 'scd_fixed': 'A2', 'scd': 'A3'}


def exp_name(arm, seed, thresh):  # same rule as semi/FixMatchSCD.py: default_exp
    tags = [arm]
    if arm in ('scd', 'scd_fixed'):
        tags.append(f's{scale}')
    if thresh:
        tags.append(f't{thresh}')
    return f'FixMatchSCD_{"_".join(tags)}_{dataset}_seed{seed}'


def load(arm, seed, thresh):
    path = os.path.join(summary_dir, exp_name(arm, seed, thresh) + '.json')
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fmt(value, digits=4):
    return f'{value:.{digits}f}' if isinstance(value, (int, float)) else '-'


def mean_std(values, digits=4):
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return '-'
    if len(values) == 1:
        return f'{values[0]:.{digits}f}'
    return f'{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}'


HEAD = ('| Arm | Seed | Thresh | Best mDice (Model) | Best mDice (EMA) | Primary mDice | Last mHD95 (EMA) | '
        'Scale s (EMA) | Select rate | FG share | Feat. norm | Head w norm | Train Time (s) | Epochs |')
SEP = ('| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: '
       '| :---: | :---: |')
lines = [f'# Classification-head comparison: {dataset} (scale init s = {scale}, '
         f'thresholds = {thresh_tag or "dataset YAML"})', '',
         'Per run. "Thresh" is the pseudo-label threshold (the dataset YAML\'s value where empty). '
         '"Scale s (EMA)" is the teacher scale at the end of training. "Select rate" is the share of '
         'weak-view voxels whose teacher confidence cleared conf_thresh in the last epoch and "FG share" '
         'the share of those voxels that are not background. "Feat. norm" and "Head w norm" are means over '
         'the last epoch: the norm of the decoder features the classifier reads, and the raw class-weight '
         'norm. A1 normalises the class weights and A2 / A3 normalise weights and features, so for them '
         '"Head w norm" is only a comparison with A0 and does not enter the logits.', '',
         'Acceptance-rate check (stage 2 of docs/SCD_HEAD_STAGE1_EXPERIMENTS.md): a head can only be '
         'compared with A0 at a matching Select rate. Read across rows with equal Select rate, using the '
         'per-epoch series in each run\'s epoch_metrics.csv for the whole-training rate, or run '
         'scripts/scd_acceptance_match.py on this checkpoint root.', '', HEAD, SEP]
per_group = {(arm, thresh): [] for arm in arms for thresh in thresholds}
for seed in seeds:
    for thresh in thresholds:
        for arm in arms:
            d = load(arm, seed, thresh)
            label = f'{IDS[arm]} {arm}'
            if d is None:
                lines.append(f'| {label} | {seed} | {thresh} | - | - | - | - | - | - | - | - | - | - | MISSING |')
                continue
            per_group[(arm, thresh)].append(d)
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}/{} |'.format(
                label, seed, thresh or 'yaml', fmt(d.get('best_mdice_model')), fmt(d.get('best_mdice_ema')),
                fmt(d.get('best_mdice_primary')), fmt(d.get('last_mhd95_ema'), 2),
                fmt(d.get('last_scd_scale_ema'), 3), fmt(d.get('last_select_rate'), 3),
                fmt(d.get('last_select_fg_share'), 3), fmt(d.get('last_feat_norm_mean'), 3),
                fmt(d.get('last_head_w_norm_mean'), 3), fmt(d.get('total_train_time_sec'), 1),
                d.get('epochs_completed', 0), d.get('total_epochs', 0)))

lines += ['', f'Across seeds ({", ".join(seeds)}): mean ± std of the best Dice, the mean last-epoch scale '
          'and selection rate.', '',
          '| Arm | Thresh | Runs | Best mDice (Model) | Best mDice (EMA) | Primary mDice | Scale s (EMA) | Select rate |',
          '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
for thresh in thresholds:
    for arm in arms:
        runs = per_group[(arm, thresh)]
        lines.append('| {} {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            IDS[arm], arm, thresh or 'yaml', f'{len(runs)}/{len(seeds)}',
            mean_std([d.get('best_mdice_model') for d in runs]),
            mean_std([d.get('best_mdice_ema') for d in runs]),
            mean_std([d.get('best_mdice_primary') for d in runs]),
            mean_std([d.get('last_scd_scale_ema') for d in runs], 3),
            mean_std([d.get('last_select_rate') for d in runs], 3)))

text = '\n'.join(lines) + '\n'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(text)
print('\n' + text)
print(f'Comparison report saved to: {report_path}')
PYEOF

if (( ${#FAILED[@]} > 0 )); then
    echo "[Summary] Completed: ${COMPLETED[*]:-none} | Skipped: ${SKIPPED[*]:-none} | Failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "[Summary] Completed: ${COMPLETED[*]:-none} | Skipped: ${SKIPPED[*]:-none}"
