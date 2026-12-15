#!/usr/bin/env bash
# Controlled-variable launcher for L/U Gradient Path ablation (R0 / R1 / R2)
# using semi/FixMatchGradPath.py on OpenSSSS4MI:
#   - R0: Original FixMatch (Feature: g_L+g_U, Head: g_L+g_U)
#   - R1: U-Feature         (Feature: g_L+g_U, Head: g_L)
#   - R2: U-Head            (Feature: g_L,     Head: g_L+g_U)

set -euo pipefail

for _d in /data/lhy_data/tmp /var/tmp /tmp; do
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
BEIJING_TZ="Asia/Shanghai"

DATASET="FLARE10"
SEED="2026"
MODES_CSV="R0,R1,R2"
GPUS_SPEC="auto"
CHECKPOINT_PATH="/data/lhy_data/SemiGen/checkpoints/OpenSSSS4MI_GradPath"
BASE_DIR=""
MIN_FREE_MEM_MB=16000
MAX_GPU_UTIL=15
POLL_INTERVAL_SEC=5
DRY_RUN=0
PYTHON_BIN="${PYTHON_BIN:-/home/hongyu/miniconda3/envs/new/bin/python}"
EXTRA_ARGS=()

usage() {
    cat <<'USAGE'
Usage: bash scripts/run_grad_path_ablation.sh [OPTIONS] [-- EXTRA_PYTHON_ARGS...]

Options:
  --gpus SPEC              "auto" (default) or comma-separated GPU indices (e.g. "0,1,2", "5").
  --dataset NAME           Dataset preset in utils/datasets.py (default: FLARE10).
  --seed INT               Random seed (default: 2026).
  --modes LIST             Comma-separated modes from {R0,R1,R2} (default: R0,R1,R2).
  --checkpoint-path DIR    Root output directory for checkpoints/logs/summaries.
  --base-dir DIR           Optional dataset root directory override (--base_dir).
  --python BIN             Python executable (default: /home/hongyu/miniconda3/envs/new/bin/python).
  --dry-run                Print planned commands without executing.
  -h, --help               Show this help.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)            GPUS_SPEC="$2"; shift 2 ;;
        --dataset)         DATASET="$2"; shift 2 ;;
        --seed)            SEED="$2"; shift 2 ;;
        --modes)           MODES_CSV="$2"; shift 2 ;;
        --checkpoint-path) CHECKPOINT_PATH="$2"; shift 2 ;;
        --base-dir)        BASE_DIR="$2"; shift 2 ;;
        --min-free-mem)    MIN_FREE_MEM_MB="$2"; shift 2 ;;
        --max-util)        MAX_GPU_UTIL="$2"; shift 2 ;;
        --python)          PYTHON_BIN="$2"; shift 2 ;;
        --dry-run)         DRY_RUN=1; shift ;;
        --)                shift; EXTRA_ARGS+=("$@"); break ;;
        -h|--help)         usage; exit 0 ;;
        *)                 echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

beijing_now() { TZ="${BEIJING_TZ}" date '+%Y-%m-%d %H:%M:%S'; }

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

IFS=',' read -r -a MODES <<< "${MODES_CSV}"
SELECTED_GPUS=()
if [[ "${GPUS_SPEC}" == "auto" ]]; then
    while IFS=',' read -r idx free_mb util; do
        idx="${idx// /}"; free_mb="${free_mb// /}"; util="${util// /}"
        if [[ "${free_mb}" -ge "${MIN_FREE_MEM_MB}" && "${util}" -le "${MAX_GPU_UTIL}" ]]; then
            SELECTED_GPUS+=("${idx}")
        fi
    done < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
else
    IFS=',' read -r -a SELECTED_GPUS <<< "${GPUS_SPEC}"
fi

if (( ${#SELECTED_GPUS[@]} == 0 )); then
    echo "[ERROR] No eligible GPUs found (spec=${GPUS_SPEC})." >&2
    exit 1
fi

LOG_DIR="${CHECKPOINT_PATH}/ablation_logs"
SUMMARY_DIR="${CHECKPOINT_PATH}/summaries"
REPORT_PATH="${CHECKPOINT_PATH}/grad_path_comparison_${DATASET}_seed${SEED}.md"
mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}"

echo "[$(beijing_now)] GradPath Ablation: dataset=${DATASET} seed=${SEED} modes=${MODES_CSV} gpus=${SELECTED_GPUS[*]}"

NUM_SLOTS=${#SELECTED_GPUS[@]}
SLOT_PID=()
SLOT_MODE=()
SLOT_LOG=()
for (( s=0; s<NUM_SLOTS; s++ )); do
    SLOT_PID[$s]=""
    SLOT_MODE[$s]=""
    SLOT_LOG[$s]=""
done
COMPLETED=()
FAILED=()

launch_mode() {
    local slot="$1"
    local mode="$2"
    local gpu="${SELECTED_GPUS[$slot]}"
    local exp_name="FixMatchGradPath_${mode}_${DATASET}_seed${SEED}"
    local summary_file="${SUMMARY_DIR}/${exp_name}.json"
    local log_file="${LOG_DIR}/${exp_name}.log"
    local numa_prefix
    numa_prefix="$(numa_prefix_for_gpu "${gpu}")"

    local cmd=(
        "${PYTHON_BIN}" -u "${PROJECT_ROOT}/semi/FixMatchGradPath.py"
        --cli_dataset "${DATASET}"
        --u_grad_mode "${mode}"
        --seed "${SEED}"
        --device "cuda:0"
        --exp "${exp_name}"
        --checkpoint_path "${CHECKPOINT_PATH}"
        --summary_file "${summary_file}"
    )
    if [[ -n "${BASE_DIR}" ]]; then
        cmd+=(--base_dir "${BASE_DIR}")
    fi
    if (( ${#EXTRA_ARGS[@]} > 0 )); then
        cmd+=("${EXTRA_ARGS[@]}")
    fi

    echo "[$(beijing_now)] LAUNCH ${mode} on GPU ${gpu} -> ${log_file}"
    if (( DRY_RUN == 1 )); then
        echo "  CUDA_VISIBLE_DEVICES=${gpu} ${numa_prefix} ${cmd[*]}"
        COMPLETED+=("${mode}")
        return
    fi

    if (( NUM_SLOTS == 1 )); then
        set +e
        if [[ -n "${numa_prefix}" ]]; then
            # shellcheck disable=SC2086
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" ${numa_prefix} "${cmd[@]}" ) 2>&1 | tee -a "${log_file}"
            rc=${PIPESTATUS[0]}
        else
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}" ) 2>&1 | tee -a "${log_file}"
            rc=${PIPESTATUS[0]}
        fi
        set -e
        if (( rc == 0 )); then COMPLETED+=("${mode}"); else FAILED+=("${mode}(rc=${rc})"); fi
    else
        if [[ -n "${numa_prefix}" ]]; then
            # shellcheck disable=SC2086
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" ${numa_prefix} "${cmd[@]}" ) > "${log_file}" 2>&1 &
        else
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}" ) > "${log_file}" 2>&1 &
        fi
        SLOT_PID[$slot]=$!
        SLOT_MODE[$slot]="${mode}"
        SLOT_LOG[$slot]="${log_file}"
    fi
}

if (( NUM_SLOTS == 1 || DRY_RUN == 1 )); then
    for mode in "${MODES[@]}"; do
        launch_mode 0 "${mode}"
    done
else
    next_idx=0; running=0; total=${#MODES[@]}
    while (( next_idx < total || running > 0 )); do
        for (( s=0; s<NUM_SLOTS; s++ )); do
            pid="${SLOT_PID[$s]}"
            if [[ -n "${pid}" ]] && ! kill -0 "${pid}" 2>/dev/null; then
                set +e; wait "${pid}"; rc=$?; set -e
                m="${SLOT_MODE[$s]}"
                if (( rc == 0 )); then COMPLETED+=("${m}"); else FAILED+=("${m}(rc=${rc})"); fi
                SLOT_PID[$s]=""; SLOT_MODE[$s]=""; SLOT_LOG[$s]=""
                running=$(( running - 1 ))
            fi
        done
        for (( s=0; s<NUM_SLOTS; s++ )); do
            if (( next_idx >= total )); then break; fi
            if [[ -z "${SLOT_PID[$s]}" ]]; then
                launch_mode "${s}" "${MODES[$next_idx]}"
                next_idx=$(( next_idx + 1 ))
                running=$(( running + 1 ))
            fi
        done
        if (( running > 0 )); then sleep "${POLL_INTERVAL_SEC}"; fi
    done
fi

if (( DRY_RUN == 0 )); then
"${PYTHON_BIN}" - "${SUMMARY_DIR}" "${REPORT_PATH}" "${DATASET}" "${SEED}" "${MODES_CSV}" <<'PYEOF'
import json, os, sys
summary_dir, report_path, dataset, seed, modes_csv = sys.argv[1:6]
modes = [m.strip() for m in modes_csv.split(',') if m.strip()]
rows = []
for m in modes:
    p = os.path.join(summary_dir, f"FixMatchGradPath_{m}_{dataset}_seed{seed}.json")
    if not os.path.exists(p):
        rows.append((m, '-', '-', '-', '-', '-', '-', 'MISSING'))
        continue
    d = json.load(open(p, encoding='utf-8'))
    fmt = lambda v, k=4: f"{v:.{k}f}" if isinstance(v, (int, float)) else "-"
    rows.append((
        d.get('u_grad_mode', m),
        d.get('u_grad_desc', '-'),
        fmt(d.get('best_mdice_model'), 4),
        fmt(d.get('best_mdice_ema'), 4),
        fmt(d.get('best_mdice_primary'), 4),
        fmt(d.get('last_mhd95_ema'), 2),
        fmt(d.get('total_train_time_sec'), 1),
        f"{d.get('epochs_completed', 0)}/{d.get('total_epochs', 0)}",
    ))
lines = [
    f"# FixMatch L/U Gradient Path Comparison: {dataset} (seed={seed})",
    "",
    "| Mode | Routing | Best mDice (Model) | Best mDice (EMA) | Primary mDice | Last mHD95 (EMA) | Train Time (s) | Epochs |",
    "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
]
for r in rows:
    lines.append("| " + " | ".join(r) + " |")
text = "\n".join(lines) + "\n"
open(report_path, 'w', encoding='utf-8').write(text)
print("\n" + text)
PYEOF
fi

if (( ${#FAILED[@]} > 0 )); then
    echo "[Summary] Completed: ${COMPLETED[*]:-none} | Failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "[Summary] Completed: ${COMPLETED[*]}"
