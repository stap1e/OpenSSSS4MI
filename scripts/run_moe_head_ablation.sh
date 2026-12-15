#!/usr/bin/env bash
# Paired launcher for the MoE classification-head study on FixMatch, using semi/FixMatchMoE.py.
# Arms of docs/MOE_HEAD_EXPERIMENT_DESIGN.md; `--arms` takes the ID (case-insensitive) or a
# main-arm head name (single, avg, concat, split, adaptive):
#
#   ID          --head     extra flags                                  what changes
#   H0          single     -                                            control, unet_3D_wtcls classifier
#   H1          avg        -                                            K=4 linear heads, sqrt(K) * mean
#   H2          concat     -                                            K=4 heads, linear combiner
#   H3          split      -                                            4 x 4-channel groups, summed
#   H4          adaptive   -                                            K heads + per-voxel gate (main)
#   H5          adaptive   --div_weight 0.05 --balance_weight 0.01      H4 + diversity + balance
#   H4_K2       adaptive   --num_heads 2                                number of heads
#   H4_K8       adaptive   --num_heads 8
#   H4_T05      adaptive   --gate_temp 0.5                              gate temperature
#   H4_T2       adaptive   --gate_temp 2.0
#   H4_GH16     adaptive   --gate_hidden 16                             MLP gate
#   H4_GSAMPLE  adaptive   --gate_scope sample                          one alpha per sample
#   H4_GROUPED  adaptive   --expert_prior grouped                       channel-grouped experts
#   H4_UNIT     adaptive   --head_scale unit                            unit logit scale
#   H4_DIV      adaptive   --div_weight 0.05                            weight-diversity aux only
#   H4_BAL      adaptive   --balance_weight 0.01                        load-balance aux only
#   H4_DIVBAL   adaptive   --div_weight 0.05 --balance_weight 0.01      both aux terms
#
# One run per (arm, seed), launched seed by seed with every arm of that seed next to each
# other; for one seed all arms start from the same weights and only the head differs. The
# H5 / aux weights (0.05, 0.01) are provisional pending the smoke sweep; `-- EXTRA_ARGS`
# overrides them. Aux arms (H5, H4_DIV, H4_BAL, H4_DIVBAL) require `--protocol fast`, so
# `--protocol reference` is rejected with any of them. Every run passes `--paradigm
# ema_teacher`.
#
# Runs are resumable (the runner continues from latest.pth) and a finished run is skipped
# when its summary already reports epochs_completed >= total_epochs. After the run loop the
# comparison report is written to <checkpoint-path>/moe_head_<dataset>_seeds<seed-tag>.md.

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
METHOD="FixMatchMoE"

# ---- Defaults ----
DATASET="FLARE10"
SEEDS_CSV="2026"
ARMS_CSV="H0,H1,H2,H3,H4"
PROTOCOL="fast"
LAMBDA_U="1.0"
GPUS_SPEC="auto"
CHECKPOINT_PATH="./checkpoints/MoE_Head"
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
Usage: bash scripts/run_moe_head_ablation.sh [OPTIONS] [-- EXTRA_PYTHON_ARGS...]

Paired launcher for the MoE classification-head study on FixMatch
(semi/FixMatchMoE.py). One run per (arm, seed); for one seed all arms start
from the same weights and differ only in the classification head.

Arms (--arms takes these IDs, case-insensitive):
  H0          single     control, unet_3D_wtcls classifier (--head single)
  H1          avg        K=4 linear heads, sqrt(K) * mean (--head avg)
  H2          concat     K=4 heads, linear combiner (--head concat)
  H3          split      4 x 4-channel groups, summed (--head split)
  H4          adaptive   K heads + per-voxel input-dependent gate (--head adaptive)
  H5          adaptive   H4 + --div_weight 0.05 --balance_weight 0.01 (full mechanism arm)
  H4_K2       adaptive   --num_heads 2
  H4_K8       adaptive   --num_heads 8
  H4_T05      adaptive   --gate_temp 0.5
  H4_T2       adaptive   --gate_temp 2.0
  H4_GH16     adaptive   --gate_hidden 16
  H4_GSAMPLE  adaptive   --gate_scope sample
  H4_GROUPED  adaptive   --expert_prior grouped
  H4_UNIT     adaptive   --head_scale unit
  H4_DIV      adaptive   --div_weight 0.05
  H4_BAL      adaptive   --balance_weight 0.01
  H4_DIVBAL   adaptive   --div_weight 0.05 --balance_weight 0.01
The main-arm head names single, avg, concat, split, adaptive are accepted too.
H5 / aux weights are provisional until the smoke sweep; `-- EXTRA_ARGS` overrides them.
Aux arms (H5, H4_DIV, H4_BAL, H4_DIVBAL) require --protocol fast.

Options:
  --gpus SPEC              "auto" (default) to pick idle GPUs via nvidia-smi, or
                           comma-separated GPU indices (e.g. "0,1", "5").
  --dataset NAME           Dataset preset in utils/datasets.py (default: FLARE10).
  --seeds LIST             Comma-separated seeds; every arm runs once per seed
                           (default: 2026).
  --arms LIST              Comma-separated arms from the table above
                           (default: H0,H1,H2,H3,H4).
  --protocol NAME          reference or fast (default: fast). Aux arms need fast.
  --lambda-u VALUE         --loss_u_weight passed to every run (default: 1.0).
  --checkpoint-path DIR    Root output directory for checkpoints/logs/summaries
                           (default: ./checkpoints/MoE_Head).
  --base-dir DIR           Optional dataset root directory override (--base_dir).
  --min-free-mem MB        Min free memory (MiB) when --gpus auto (default: 16000).
  --max-util PCT           Max GPU utilization (%) when --gpus auto (default: 15).
  --python BIN             Python executable (default: $PYTHON_BIN or python).
  --allow-cpu              Skip the check that the Python environment can use CUDA.
  --dry-run                Print selected GPUs and commands without running.
  -h, --help               Show this help.

Output layout under --checkpoint-path:
  ablation_logs/<exp>.log          run log (tee when one GPU, file when several)
  summaries/<exp>.json             per-run summary written by the entry
  moe_head_<DATASET>_seeds<S>.md   comparison report after the run loop
  where <exp> = FixMatchMoE_<ARM>_<DATASET>_seed<seed> and <S> = seeds joined by '-'.
  A run whose summary already has epochs_completed >= total_epochs is skipped;
  an interrupted run resumes through the entry's latest checkpoint.

Report columns: per-run best mDice (model / EMA / primary), last mHD95 (EMA),
head params, last-epoch alpha entropy (mean per-voxel entropy of alpha) and
alpha max share (largest marginal mean alpha_k over sampled voxels, >= 1/K;
not the mean per-voxel max; adaptive arms only), head-logit correlation and
head-weight cosine means, teacher weak-view
acceptance (`Select rate`, `FG share`: share of sampled weak-view voxels whose
teacher confidence cleared conf_thresh and the foreground share of those;
sampled at strides (2, 4, 4) and paired student/teacher per step), train time,
epochs and status; then an across-seed mean +/- std table.
H0 (--head single) reports Select rate / FG share too (the teacher acceptance
is logged for the baseline), but has no routing or head-diversity metrics:
alpha entropy/max share and head corr/wcos means are '-' for H0. Any column
is '-' when its key is absent from the summary (e.g. an older run).

EXTRA_ARGS after `--` are appended verbatim to every run's command. Use them for
entry flags the arm map does not expose (e.g. --gate_init_std, --gate_norm,
--gate_entropy_weight, --conf_thresh), or to override an arm value (e.g. a
different --div_weight for H5). Do not override --exp, --seed, --checkpoint_path
or --summary_file there: the launcher derives skip, log, summary and report
paths from the arm, seed and checkpoint root.

Examples:
  # Main comparison: H0..H4, seed 2026, on an idle GPU picked automatically
  bash scripts/run_moe_head_ablation.sh

  # H5 plus the mechanism ablations, two seeds, queued on GPUs 0 and 1
  bash scripts/run_moe_head_ablation.sh --gpus 0,1 --seeds 2026,1024 \
      --arms H5,H4_K2,H4_K8,H4_T05,H4_T2,H4_GH16,H4_GSAMPLE,H4_GROUPED,H4_UNIT,H4_DIV,H4_BAL,H4_DIVBAL

  # Every arm on one seed with an explicit checkpoint root
  bash scripts/run_moe_head_ablation.sh --arms H0,H1,H2,H3,H4,H5 --checkpoint-path ./checkpoints/MoE_Head

  # Override the provisional aux weights and add the gate-entropy term
  bash scripts/run_moe_head_ablation.sh --arms H4_DIV -- --div_weight 0.1 --gate_entropy_weight 0.01

  # Dry run: show the planned commands and GPU assignment only
  bash scripts/run_moe_head_ablation.sh --dry-run
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)            GPUS_SPEC="$2"; shift 2 ;;
        --dataset)         DATASET="$2"; shift 2 ;;
        --seeds)           SEEDS_CSV="$2"; shift 2 ;;
        --arms)            ARMS_CSV="$2"; shift 2 ;;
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

# Canonical arm ID: H0..H5 / H4_* (any case) or a main-arm head name.
canonical_arm() {
    local upper
    upper="$(tr '[:lower:]' '[:upper:]' <<< "$1")"
    case "${upper}" in
        H0|SINGLE|LINEAR)             echo "H0" ;;
        H1|AVG|AVERAGE)               echo "H1" ;;
        H2|CONCAT|CONCATENATE)        echo "H2" ;;
        H3|SPLIT|SPLIT4)              echo "H3" ;;
        H4|ADAPTIVE|MOE)              echo "H4" ;;
        H5|H4_K2|H4_K8|H4_T05|H4_T2|H4_GH16|H4_GSAMPLE|H4_GROUPED|H4_UNIT|H4_DIV|H4_BAL|H4_DIVBAL)
                                      echo "${upper}" ;;
        *)                            echo "" ;;
    esac
}

# Arms that switch on the optional auxiliary losses; the entry only supports them on the
# fast EMA-teacher step (--paradigm ema_teacher --protocol fast).
needs_aux() {
    case "$1" in
        H5|H4_DIV|H4_BAL|H4_DIVBAL) return 0 ;;
        *)                          return 1 ;;
    esac
}

mapfile -t ARMS < <(csv_list "${ARMS_CSV}")
mapfile -t SEEDS < <(csv_list "${SEEDS_CSV}")
(( ${#ARMS[@]} > 0 && ${#SEEDS[@]} > 0 )) || { echo "[Error] Empty --arms or --seeds." >&2; exit 1; }
for i in "${!ARMS[@]}"; do
    name="$(canonical_arm "${ARMS[$i]}")"
    if [[ -z "${name}" ]]; then
        echo "[Error] Unknown arm '${ARMS[$i]}'. Choose H0..H5, a mechanism arm" >&2
        echo "        (H4_K2, H4_K8, H4_T05, H4_T2, H4_GH16, H4_GSAMPLE, H4_GROUPED, H4_UNIT," >&2
        echo "        H4_DIV, H4_BAL, H4_DIVBAL), or a main-arm name single/avg/concat/split/adaptive." >&2
        exit 1
    fi
    ARMS[$i]="${name}"
done
for seed in "${SEEDS[@]}"; do
    [[ "${seed}" =~ ^[0-9]+$ ]] || { echo "[Error] Seed '${seed}' is not an integer." >&2; exit 1; }
done
if [[ "${PROTOCOL}" != "fast" ]]; then
    for arm in "${ARMS[@]}"; do
        if needs_aux "${arm}"; then
            echo "[Error] Arm '${arm}' switches on auxiliary losses, which require --protocol fast (got '${PROTOCOL}')." >&2
            exit 1
        fi
    done
fi

SEED_TAG="$(IFS='-'; echo "${SEEDS[*]}")"

# Same rule the launcher always passes explicitly: FixMatchMoE_<ARM>_<DATASET>_seed<seed>.
exp_name_for() {
    local arm="$1" seed="$2"
    echo "${METHOD}_${arm}_${DATASET}_seed${seed}"
}

# Tasks in launch order: seed, then arm, so one seed's arms run next to each other.
# A task is "arm:seed".
TASKS=()
for seed in "${SEEDS[@]}"; do
    for arm in "${ARMS[@]}"; do TASKS+=("${arm}:${seed}"); done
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
REPORT_PATH="${CHECKPOINT_PATH}/moe_head_${DATASET}_seeds${SEED_TAG}.md"

echo "============================================================"
echo "MoE classification-head launcher (semi/${METHOD}.py)"
echo "Time (Beijing)  : $(beijing_now)"
echo "Dataset         : ${DATASET}   protocol=${PROTOCOL}   lambda_u=${LAMBDA_U}"
echo "Arms x seeds    : ${ARMS[*]} x ${SEEDS[*]}  (${#TASKS[@]} runs)"
echo "Selected GPUs   : ${SELECTED_GPUS[*]} (concurrency=${#SELECTED_GPUS[@]})"
echo "Checkpoint root : ${CHECKPOINT_PATH}"
echo "Report          : ${REPORT_PATH}"
echo "TMPDIR          : ${TMPDIR:-default}"
echo "Dry run         : ${DRY_RUN}"
echo "============================================================"

# Fills ARM_HEAD (`--head`) and ARM_FLAGS (extra entry flags) for one arm.
arm_flags() {
    local arm="$1"
    ARM_HEAD=""
    ARM_FLAGS=()
    case "${arm}" in
        H0) ARM_HEAD="single" ;;
        H1) ARM_HEAD="avg" ;;
        H2) ARM_HEAD="concat" ;;
        H3) ARM_HEAD="split" ;;
        H4) ARM_HEAD="adaptive" ;;
        H5) ARM_HEAD="adaptive"; ARM_FLAGS=(--div_weight 0.05 --balance_weight 0.01) ;;
        H4_K2) ARM_HEAD="adaptive"; ARM_FLAGS=(--num_heads 2) ;;
        H4_K8) ARM_HEAD="adaptive"; ARM_FLAGS=(--num_heads 8) ;;
        H4_T05) ARM_HEAD="adaptive"; ARM_FLAGS=(--gate_temp 0.5) ;;
        H4_T2) ARM_HEAD="adaptive"; ARM_FLAGS=(--gate_temp 2.0) ;;
        H4_GH16) ARM_HEAD="adaptive"; ARM_FLAGS=(--gate_hidden 16) ;;
        H4_GSAMPLE) ARM_HEAD="adaptive"; ARM_FLAGS=(--gate_scope sample) ;;
        H4_GROUPED) ARM_HEAD="adaptive"; ARM_FLAGS=(--expert_prior grouped) ;;
        H4_UNIT) ARM_HEAD="adaptive"; ARM_FLAGS=(--head_scale unit) ;;
        H4_DIV) ARM_HEAD="adaptive"; ARM_FLAGS=(--div_weight 0.05) ;;
        H4_BAL) ARM_HEAD="adaptive"; ARM_FLAGS=(--balance_weight 0.01) ;;
        H4_DIVBAL) ARM_HEAD="adaptive"; ARM_FLAGS=(--div_weight 0.05 --balance_weight 0.01) ;;
        *) echo "[Error] arm_flags: unknown arm '${arm}'." >&2; return 1 ;;
    esac
}

build_cmd() {
    # Fills the array CMD for one run; print with ${CMD[*]}, run with "${CMD[@]}".
    local arm="$1" seed="$2"
    local exp_name; exp_name="$(exp_name_for "${arm}" "${seed}")"
    arm_flags "${arm}"
    CMD=(
        "${PYTHON_BIN}" -u "${PROJECT_ROOT}/semi/${METHOD}.py"
        --cli_dataset "${DATASET}"
        --head "${ARM_HEAD}"
        --paradigm ema_teacher
    )
    # `if` rather than `cond && ...`: a false last test would make the function return
    # non-zero, and `set -e` would end the script without a message.
    if (( ${#ARM_FLAGS[@]} > 0 )); then CMD+=("${ARM_FLAGS[@]}"); fi
    CMD+=(
        --protocol "${PROTOCOL}"
        --loss_u_weight "${LAMBDA_U}"
        --seed "${seed}"
        --device "cuda:0"
        --exp "${exp_name}"
        --checkpoint_path "${CHECKPOINT_PATH}"
        --summary_file "${SUMMARY_DIR}/${exp_name}.json"
    )
    if [[ -n "${BASE_DIR}" ]]; then CMD+=(--base_dir "${BASE_DIR}"); fi
    if (( ${#EXTRA_ARGS[@]} > 0 )); then CMD+=("${EXTRA_ARGS[@]}"); fi
}

is_completed() {
    "${PYTHON_BIN}" - "$1" <<'PY'
import json, sys
try:
    with open(sys.argv[1], encoding='utf-8') as f:
        d = json.load(f)
    done = d.get('epochs_completed', 0) >= d.get('total_epochs', 1)
except (OSError, ValueError, TypeError, AttributeError):
    sys.exit(1)  # missing or unreadable summary -> not completed
sys.exit(0 if done else 1)
PY
}

if (( DRY_RUN == 1 )); then
    for i in "${!TASKS[@]}"; do
        IFS=':' read -r arm seed <<< "${TASKS[$i]}"
        gpu="${SELECTED_GPUS[$(( i % ${#SELECTED_GPUS[@]} ))]}"
        summary_file="${SUMMARY_DIR}/$(exp_name_for "${arm}" "${seed}").json"
        echo "[DRY-RUN] Task #$((i+1)) ${arm} seed=${seed} -> GPU ${gpu}"
        if is_completed "${summary_file}"; then
            echo "  SKIP (already completed)"
        else
            build_cmd "${arm}" "${seed}"
            echo "  CUDA_VISIBLE_DEVICES=${gpu} $(numa_prefix_for_gpu "${gpu}") $(printf '%q ' "${CMD[@]}")"
        fi
    done
    exit 0
fi

# The shared loop silently falls back to CPU when torch has no CUDA build.
if (( ALLOW_CPU == 0 )); then
    if ! "${PYTHON_BIN}" -c "import torch, torchvision; raise SystemExit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
        echo "[Error] '${PYTHON_BIN}' cannot use CUDA (or lacks torch/torchvision)." >&2
        echo "        Pass --python <training env>, e.g. --python /home/hongyu/miniconda3/envs/ecai/bin/python" >&2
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
    local arm seed key
    IFS=':' read -r arm seed <<< "${task}"
    key="${arm}:seed${seed}"
    local gpu="${SELECTED_GPUS[$slot]}"
    local exp_name; exp_name="$(exp_name_for "${arm}" "${seed}")"
    local summary_file="${SUMMARY_DIR}/${exp_name}.json"
    local log_file="${LOG_DIR}/${exp_name}.log"
    local numa_prefix; numa_prefix="$(numa_prefix_for_gpu "${gpu}")"

    if is_completed "${summary_file}"; then
        echo "[$(beijing_now)] SKIP  ${key}: already completed"
        SKIPPED+=("${key}")
        return
    fi
    build_cmd "${arm}" "${seed}"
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
"${PYTHON_BIN}" - "${SUMMARY_DIR}" "${REPORT_PATH}" "${DATASET}" "$(IFS=','; echo "${ARMS[*]}")" "$(IFS=','; echo "${SEEDS[*]}")" "${PROTOCOL}" "${LAMBDA_U}" <<'PYEOF'
import json
import os
import statistics
import sys

summary_dir, report_path, dataset, arms_csv, seeds_csv, protocol, lambda_u = sys.argv[1:8]
arms = [a.strip() for a in arms_csv.split(',') if a.strip()]
seeds = [s.strip() for s in seeds_csv.split(',') if s.strip()]
seed_tag = '-'.join(seeds)

# Arm -> (--head, extra flags). Keep in sync with arm_flags() and usage() in the shell part.
ARM_DEFS = {
    'H0': ('single', ''),
    'H1': ('avg', ''),
    'H2': ('concat', ''),
    'H3': ('split', ''),
    'H4': ('adaptive', ''),
    'H5': ('adaptive', '--div_weight 0.05 --balance_weight 0.01'),
    'H4_K2': ('adaptive', '--num_heads 2'),
    'H4_K8': ('adaptive', '--num_heads 8'),
    'H4_T05': ('adaptive', '--gate_temp 0.5'),
    'H4_T2': ('adaptive', '--gate_temp 2.0'),
    'H4_GH16': ('adaptive', '--gate_hidden 16'),
    'H4_GSAMPLE': ('adaptive', '--gate_scope sample'),
    'H4_GROUPED': ('adaptive', '--expert_prior grouped'),
    'H4_UNIT': ('adaptive', '--head_scale unit'),
    'H4_DIV': ('adaptive', '--div_weight 0.05'),
    'H4_BAL': ('adaptive', '--balance_weight 0.01'),
    'H4_DIVBAL': ('adaptive', '--div_weight 0.05 --balance_weight 0.01'),
}
ADAPTIVE_ARMS = {arm for arm, (head, _) in ARM_DEFS.items() if head == 'adaptive'}


def exp_name(arm, seed):
    return f'FixMatchMoE_{arm}_{dataset}_seed{seed}'


def load(arm, seed):
    path = os.path.join(summary_dir, exp_name(arm, seed) + '.json')
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def pick(d, *keys):
    """First non-None value among `keys`; accepts `last_<metric>` or the bare metric name."""
    for key in keys:
        value = d.get(key)
        if value is not None:
            return value
    return None


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fmt(value, digits=4):
    return f'{value:.{digits}f}' if numeric(value) else '-'


def fmt_int(value):
    return f'{int(round(value))}' if numeric(value) else '-'


def mean_std(values, digits=4):
    values = [v for v in values if numeric(v)]
    if not values:
        return '-'
    if len(values) == 1:
        return f'{values[0]:.{digits}f}'
    return f'{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}'


def adaptive_of(d, arm):
    """Whether alpha diagnostics are expected: the summary's own --head first, then the arm map."""
    head = d.get('head')
    if not isinstance(head, str):
        moe_config = d.get('moe_config')
        if isinstance(moe_config, dict):
            head = moe_config.get('head')
    if isinstance(head, str):
        return head == 'adaptive'
    return arm in ADAPTIVE_ARMS


def fields_of(d, arm):
    """Report fields of one loaded summary; alpha columns stay None for non-adaptive arms."""
    adaptive = adaptive_of(d, arm)
    return {
        'best_model': d.get('best_mdice_model'),
        'best_ema': d.get('best_mdice_ema'),
        'primary': d.get('best_mdice_primary'),
        'mhd95_ema': d.get('last_mhd95_ema'),
        'head_params': pick(d, 'head_params', 'last_head_params'),
        'alpha_entropy': pick(d, 'last_alpha_entropy', 'alpha_entropy') if adaptive else None,
        'alpha_max_share': pick(d, 'last_alpha_max_share', 'alpha_max_share') if adaptive else None,
        'head_corr': pick(d, 'last_head_corr_mean', 'head_corr_mean'),
        'head_wcos': pick(d, 'last_head_wcos_mean', 'head_wcos_mean'),
        'select_rate': pick(d, 'last_select_rate', 'select_rate'),
        'select_fg_share': pick(d, 'last_select_fg_share', 'select_fg_share'),
        'train_time': d.get('total_train_time_sec'),
        'completed': d.get('epochs_completed'),
        'total': d.get('total_epochs'),
    }


def status_of(d):
    """OK: all epochs done; PARTIAL: summary present with fewer epochs; MISSING handled by caller."""
    completed, total = d.get('epochs_completed'), d.get('total_epochs')
    if numeric(total) and total > 0 and numeric(completed) and completed < total:
        return 'PARTIAL'
    return 'OK'


def epochs_of(f):
    if numeric(f['completed']) and numeric(f['total']):
        return f"{int(f['completed'])}/{int(f['total'])}"
    if numeric(f['completed']):
        return f"{int(f['completed'])}/?"
    return '-'


HEAD = ('| Arm | Seed | Best mDice (Model) | Best mDice (EMA) | Primary mDice | Last mHD95 (EMA) | '
        'Head Params | Alpha Entropy | Alpha Max Share | Head Corr Mean | Head WCos Mean | '
        'Select rate | FG share | Train Time (s) | Epochs | Status |')
SEP = ('| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: '
       '| :---: | :---: | :---: | :---: | :---: |')

lines = [
    f'# MoE classification-head ablation: {dataset} (seeds = {seed_tag})',
    '',
    f'Protocol `{protocol}`, `--loss_u_weight {lambda_u}`. Per run: `--head` and the extra flags of '
    'each arm, on top of the entry defaults:',
    '',
    '| Arm | --head | Extra flags |',
    '| :--- | :--- | :--- |',
]
for arm in arms:
    head, flags = ARM_DEFS.get(arm, ('?', ''))
    lines.append(f'| {arm} | {head} | {flags or "-"} |')
lines += [
    '',
    '`Best mDice (Model)` / `Best mDice (EMA)` are the best validation mean Dice of the student and '
    'the EMA teacher over training; `Primary mDice` is their per-run maximum, the primary comparison '
    'value. `Last mHD95 (EMA)` is the EMA teacher mean HD95 in the last epoch. `Head Params` is the '
    'parameter count of the classification head only (H0 included).',
    '',
    '`Alpha Entropy` is the last-epoch mean per-voxel entropy of the gate distribution; '
    '`Alpha Max Share` is the largest marginal mean alpha_k over sampled voxels (>= 1/K; not the mean '
    'per-voxel max). Only adaptive arms have a gate, so non-adaptive arms (H0..H3) show `-`; they '
    'also show `-` when the entry reports no such field. '
    '`Head Corr Mean` is the mean pairwise Pearson correlation of per-head logits over sampled '
    'voxels/classes and `Head WCos Mean` the mean pairwise cosine of the flattened head weights; '
    'both last epoch. H0 has no routing or head-diversity metrics (it is a single linear head), so '
    'its alpha, head-correlation and head-cosine columns are `-`.',
    '',
    '`Select rate` and `FG share` describe the EMA teacher on the weak view, on a (2, 4, 4) strided '
    'subsample of each weak batch: `Select rate` is the share of sampled voxels whose teacher '
    'confidence reached `conf_thresh` in the last epoch, and `FG share` the share of those selected '
    'voxels whose predicted class is not background. A teacher forward is paired with the next '
    'grad-enabled student forward of the same step (FixMatch order), so validation forwards never '
    'count. The entry logs teacher acceptance for the single baseline H0 too, so both columns are '
    'reported for H0 as well; a `-` here only means the summary lacks the key (e.g. an older run).',
    '',
    '`Train Time (s)` is the runner wall-clock for the run, `Epochs` is `epochs_completed/total_epochs`, '
    'and `Status` is `OK` (all epochs done), `PARTIAL` (summary written, fewer epochs; the run failed '
    'or was interrupted) or `MISSING` (no summary). A run whose summary already reached all epochs is '
    'skipped by the launcher; an interrupted run resumes through the runner. The across-seed table '
    'uses `OK` runs only; `Runs` counts them against the requested seeds and mean ± is the sample '
    'standard deviation (a single run shows its value only).',
    '',
    'H5 and the aux arms H4_DIV / H4_BAL / H4_DIVBAL use provisional weights (`--div_weight 0.05`, '
    '`--balance_weight 0.01`) pending the smoke sweep; `-- EXTRA_ARGS` overrides them per invocation.',
    '',
    HEAD,
    SEP,
]

per_arm = {arm: [] for arm in arms}
for seed in seeds:
    for arm in arms:
        d = load(arm, seed)
        if d is None:
            lines.append('| ' + ' | '.join([arm, str(seed)] + ['-'] * 13 + ['MISSING']) + ' |')
            continue
        f = fields_of(d, arm)
        status = status_of(d)
        if status == 'OK':
            per_arm[arm].append(f)
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            arm, seed, fmt(f['best_model']), fmt(f['best_ema']), fmt(f['primary']),
            fmt(f['mhd95_ema'], 2), fmt_int(f['head_params']),
            fmt(f['alpha_entropy']), fmt(f['alpha_max_share']),
            fmt(f['head_corr']), fmt(f['head_wcos']),
            fmt(f['select_rate'], 3), fmt(f['select_fg_share'], 3),
            fmt(f['train_time'], 1), epochs_of(f), status))

lines += [
    '',
    f'Across seeds ({", ".join(seeds)}): mean ± std over `OK` runs of the best Dice, the last-epoch '
    'mechanism diagnostics, teacher acceptance and the run cost.',
    '',
    '| Arm | Runs | Best mDice (Model) | Best mDice (EMA) | Primary mDice | Last mHD95 (EMA) | '
    'Head Params | Alpha Entropy | Alpha Max Share | Head Corr Mean | Head WCos Mean | Select rate | '
    'Train Time (s) |',
    '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
]
for arm in arms:
    runs = per_arm[arm]

    def col(key, digits=4, _runs=runs):
        return mean_std([f[key] for f in _runs], digits)

    lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
        arm, f'{len(runs)}/{len(seeds)}',
        col('best_model'), col('best_ema'), col('primary'), col('mhd95_ema', 2),
        col('head_params', 0), col('alpha_entropy'), col('alpha_max_share'),
        col('head_corr'), col('head_wcos'), col('select_rate', 3), col('train_time', 1)))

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
