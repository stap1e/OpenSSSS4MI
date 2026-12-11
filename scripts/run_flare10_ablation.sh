#!/usr/bin/env bash
# Automated GPU-selecting launcher for FLARE10 (seed=2026) semi-supervised ablation:
#   1. FixMatch (EMA Teacher baseline)  -> semi/FixMatch.py
#   2. CPS      (Original CPS, no conf) -> semi/CPS.py
#   3. NoTS     (Not Teacher-Student)   -> semi/NoTS.py
#
# Supports:
#   - Full automatic idle GPU discovery (--gpus auto, default)
#   - Manual multi-GPU parallel launch (--gpus 0,1,2)
#   - Manual single/few-GPU dynamic queue scheduling (--gpus 5 or --gpus 4,5)
#   - Per-GPU NUMA CPU/memory binding, isolated logs, and automatic comparison summary.

set -euo pipefail

# ---- writable TMPDIR for PyTorch DataLoader multiprocessing ----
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

# ---- Defaults ----
DATASET="FLARE10"
SEED="2026"
METHODS_CSV="FixMatch,CPS,NoTS"
GPUS_SPEC="auto"
CHECKPOINT_PATH="/data/lhy_data/SemiGen/checkpoints/FLARE10_Ablation"
BASE_DIR=""
MIN_FREE_MEM_MB=16000
MAX_GPU_UTIL=15
POLL_INTERVAL_SEC=5
DRY_RUN=0
PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: bash scripts/run_flare10_ablation.sh [OPTIONS] [-- EXTRA_PYTHON_ARGS...]

Options:
  --gpus SPEC              "auto" (default) to pick idle GPUs via nvidia-smi,
                           or comma-separated GPU indices (e.g. "0,1,2", "4,5", "5").
  --dataset NAME           Dataset preset in utils/datasets.py (default: FLARE10).
  --seed INT               Random seed (default: 2026).
  --methods LIST           Comma-separated methods from {FixMatch,CPS,NoTS}
                           (default: FixMatch,CPS,NoTS).
  --checkpoint-path DIR    Root output directory for checkpoints/logs/summaries.
  --base-dir DIR           Optional dataset root directory override (--base_dir).
  --min-free-mem MB        Min free memory (MiB) when --gpus auto (default: 16000).
  --max-util PCT           Max GPU utilization (%) when --gpus auto (default: 15).
  --python BIN             Python executable (default: python).
  --dry-run                Show selected GPUs, NUMA bindings, and commands without running.
  -h, --help               Show this help message.

Examples:
  # Auto-select up to 3 idle GPUs and run all 3 controls on FLARE10 seed 2026
  bash scripts/run_flare10_ablation.sh

  # Explicitly bind to GPUs 0, 1, 2 in parallel
  bash scripts/run_flare10_ablation.sh --gpus 0,1,2

  # Queue all 3 controls on a single GPU (GPU 5)
  bash scripts/run_flare10_ablation.sh --gpus 5

  # Preview auto GPU selection without launching
  bash scripts/run_flare10_ablation.sh --dry-run
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)            GPUS_SPEC="$2"; shift 2 ;;
        --dataset)         DATASET="$2"; shift 2 ;;
        --seed)            SEED="$2"; shift 2 ;;
        --methods)         METHODS_CSV="$2"; shift 2 ;;
        --checkpoint-path) CHECKPOINT_PATH="$2"; shift 2 ;;
        --base-dir)        BASE_DIR="$2"; shift 2 ;;
        --min-free-mem)    MIN_FREE_MEM_MB="$2"; shift 2 ;;
        --max-util)        MAX_GPU_UTIL="$2"; shift 2 ;;
        --python)          PYTHON_BIN="$2"; shift 2 ;;
        --dry-run)         DRY_RUN=1; shift ;;
        -h|--help)         usage; exit 0 ;;
        --)                shift; EXTRA_ARGS+=("$@"); break ;;
        *)
            echo "[Error] Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

beijing_now() {
    TZ="${BEIJING_TZ}" date '+%Y-%m-%d %H:%M:%S'
}

# Parse methods list and validate entrypoints exist
IFS=',' read -r -a METHODS <<< "${METHODS_CSV}"
if [[ ${#METHODS[@]} -eq 0 ]]; then
    echo "[Error] No methods specified." >&2
    exit 1
fi
for m in "${METHODS[@]}"; do
    if [[ ! -f "${PROJECT_ROOT}/semi/${m}.py" ]]; then
        echo "[Error] Method entry script not found: ${PROJECT_ROOT}/semi/${m}.py" >&2
        exit 1
    fi
done

# ---- GPU selection ----
SELECTED_GPUS=()

select_gpus_auto() {
    local max_needed="$1"
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "[Error] nvidia-smi not found. Specify GPUs manually with --gpus <ids>." >&2
        exit 1
    fi

    local raw_lines
    raw_lines="$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)"
    if [[ -z "${raw_lines}" ]]; then
        echo "[Error] Failed to query GPUs via nvidia-smi." >&2
        exit 1
    fi

    # Collect candidates meeting free-memory and utilization thresholds, sorted by free memory desc.
    local candidates=()
    while IFS=',' read -r idx free_mb util_pct; do
        idx="${idx// /}"
        free_mb="${free_mb// /}"
        util_pct="${util_pct// /}"
        [[ -z "${idx}" ]] && continue
        if [[ "${free_mb}" =~ ^[0-9]+$ && "${util_pct}" =~ ^[0-9]+$ ]]; then
            if (( free_mb >= MIN_FREE_MEM_MB && util_pct <= MAX_GPU_UTIL )); then
                candidates+=("${free_mb}:${idx}:${util_pct}")
            fi
        fi
    done <<< "${raw_lines}"

    if [[ ${#candidates[@]} -eq 0 ]]; then
        echo "[Error] No idle GPUs satisfy free_mem >= ${MIN_FREE_MEM_MB} MiB and util <= ${MAX_GPU_UTIL}%." >&2
        echo "Current GPU status (index, free_MiB, util_%):" >&2
        echo "${raw_lines}" >&2
        echo "Tip: lower --min-free-mem / raise --max-util, or pass --gpus <id> manually." >&2
        exit 1
    fi

    local sorted
    sorted="$(printf '%s\n' "${candidates[@]}" | sort -t: -k1,1nr)"
    while IFS=':' read -r free_mb idx util_pct; do
        SELECTED_GPUS+=("${idx}")
        echo "[Auto GPU] Selected GPU ${idx} (free=${free_mb} MiB, util=${util_pct}%)"
        if (( ${#SELECTED_GPUS[@]} >= max_needed )); then
            break
        fi
    done <<< "${sorted}"
}

if [[ "${GPUS_SPEC}" == "auto" ]]; then
    select_gpus_auto "${#METHODS[@]}"
else
    IFS=',' read -r -a _raw_gpus <<< "${GPUS_SPEC}"
    for g in "${_raw_gpus[@]}"; do
        g="${g//[^0-9]/}"
        [[ -n "${g}" ]] && SELECTED_GPUS+=("${g}")
    done
    if [[ ${#SELECTED_GPUS[@]} -eq 0 ]]; then
        echo "[Error] Invalid --gpus specification: '${GPUS_SPEC}'" >&2
        exit 1
    fi
fi

# ---- NUMA binding helper (matches 8-GPU topology in scripts/FixMatch.sh) ----
build_numa_prefix() {
    local gpu_id="$1"
    local numa_node="" node_cpus=""
    case "${gpu_id}" in
        0|1|2|3) numa_node=0; node_cpus="0-31,64-95" ;;
        4|5|6|7) numa_node=1; node_cpus="32-63,96-127" ;;
        *)       numa_node=""; node_cpus="" ;;
    esac
    if [[ -n "${numa_node}" ]]; then
        if command -v numactl >/dev/null 2>&1; then
            echo "numactl --cpunodebind=${numa_node} --membind=${numa_node}"
            return
        elif command -v taskset >/dev/null 2>&1; then
            echo "taskset -c ${node_cpus}"
            return
        fi
    fi
    echo ""
}

LOG_DIR="${CHECKPOINT_PATH}/ablation_logs"
SUMMARY_DIR="${CHECKPOINT_PATH}/ablation_summaries"
REPORT_PATH="${CHECKPOINT_PATH}/${DATASET}_seed${SEED}_comparison.md"

echo "============================================================"
echo "OpenSSSS4MI Semi-Supervised Ablation Launcher"
echo "Time (Beijing)  : $(beijing_now)"
echo "Dataset / Seed  : ${DATASET} / seed=${SEED}"
echo "Methods         : ${METHODS[*]}"
echo "Selected GPUs   : ${SELECTED_GPUS[*]} (concurrency=${#SELECTED_GPUS[@]})"
echo "Checkpoint Root : ${CHECKPOINT_PATH}"
echo "TMPDIR          : ${TMPDIR:-default}"
echo "Dry Run         : ${DRY_RUN}"
echo "============================================================"

if (( DRY_RUN == 1 )); then
    for i in "${!METHODS[@]}"; do
        m="${METHODS[$i]}"
        gpu="${SELECTED_GPUS[$(( i % ${#SELECTED_GPUS[@]} ))]}"
        exp_name="${m}_${DATASET}_seed${SEED}"
        summary_file="${SUMMARY_DIR}/${exp_name}.json"
        numa_prefix="$(build_numa_prefix "${gpu}")"
        cmd=( "${PYTHON_BIN}" "${PROJECT_ROOT}/semi/${m}.py"
              --cli_dataset "${DATASET}"
              --seed "${SEED}"
              --exp "${exp_name}"
              --device "cuda:${gpu}"
              --checkpoint_path "${CHECKPOINT_PATH}"
              --summary_file "${summary_file}" )
        [[ -n "${BASE_DIR}" ]] && cmd+=( --base_dir "${BASE_DIR}" )
        [[ ${#EXTRA_ARGS[@]} -gt 0 ]] && cmd+=( "${EXTRA_ARGS[@]}" )
        echo "[DRY-RUN] Task #$((i+1)) (${m}) -> GPU ${gpu}"
        echo "  CUDA_VISIBLE_DEVICES=${gpu} ${numa_prefix} ${cmd[*]}"
    done
    exit 0
fi

mkdir -p "${LOG_DIR}" "${SUMMARY_DIR}"

# ---- Dynamic GPU worker-pool scheduler ----
NUM_SLOTS=${#SELECTED_GPUS[@]}
SLOT_PID=()
SLOT_METHOD=()
SLOT_LOG=()
for (( s=0; s<NUM_SLOTS; s++ )); do
    SLOT_PID[$s]=""
    SLOT_METHOD[$s]=""
    SLOT_LOG[$s]=""
done

FAILED_TASKS=()
COMPLETED_TASKS=()

cleanup() {
    echo ""
    echo "[Signal] Stopping all running ablation tasks..."
    for (( s=0; s<NUM_SLOTS; s++ )); do
        if [[ -n "${SLOT_PID[$s]}" ]] && kill -0 "${SLOT_PID[$s]}" 2>/dev/null; then
            kill -TERM "${SLOT_PID[$s]}" 2>/dev/null || true
        fi
    done
    wait 2>/dev/null || true
    exit 130
}
trap cleanup INT TERM

launch_task_on_slot() {
    local slot="$1"
    local method="$2"
    local gpu="${SELECTED_GPUS[$slot]}"
    local exp_name="${method}_${DATASET}_seed${SEED}"
    local log_file="${LOG_DIR}/${exp_name}.log"
    local summary_file="${SUMMARY_DIR}/${exp_name}.json"
    local numa_prefix
    numa_prefix="$(build_numa_prefix "${gpu}")"

    local cmd=( "${PYTHON_BIN}" "${PROJECT_ROOT}/semi/${method}.py"
                --cli_dataset "${DATASET}"
                --seed "${SEED}"
                --exp "${exp_name}"
                --device "cuda:${gpu}"
                --checkpoint_path "${CHECKPOINT_PATH}"
                --summary_file "${summary_file}" )
    if [[ -n "${BASE_DIR}" ]]; then
        cmd+=( --base_dir "${BASE_DIR}" )
    fi
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        cmd+=( "${EXTRA_ARGS[@]}" )
    fi

    echo "[$(beijing_now)] LAUNCH ${method} on GPU ${gpu} | log: ${log_file}"
    if (( NUM_SLOTS == 1 )); then
        # Single-GPU sequential mode: stream to both console and log file.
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
        if (( rc == 0 )); then
            echo "[$(beijing_now)] DONE   ${method} on GPU ${gpu} (exit=0)"
            COMPLETED_TASKS+=("${method}")
        else
            echo "[$(beijing_now)] FAILED ${method} on GPU ${gpu} (exit=${rc}) -> see ${log_file}" >&2
            FAILED_TASKS+=("${method}(rc=${rc})")
        fi
    else
        # Multi-GPU parallel pool: launch asynchronously into dedicated log file.
        if [[ -n "${numa_prefix}" ]]; then
            # shellcheck disable=SC2086
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" ${numa_prefix} "${cmd[@]}" ) > "${log_file}" 2>&1 &
        else
            ( cd "${PROJECT_ROOT}" && CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}" ) > "${log_file}" 2>&1 &
        fi
        SLOT_PID[$slot]=$!
        SLOT_METHOD[$slot]="${method}"
        SLOT_LOG[$slot]="${log_file}"
    fi
}

if (( NUM_SLOTS == 1 )); then
    for method in "${METHODS[@]}"; do
        launch_task_on_slot 0 "${method}"
    done
else
    next_idx=0
    total_tasks=${#METHODS[@]}
    running_count=0

    while (( next_idx < total_tasks || running_count > 0 )); do
        # 1. Reap any finished slots
        for (( s=0; s<NUM_SLOTS; s++ )); do
            pid="${SLOT_PID[$s]}"
            if [[ -n "${pid}" ]] && ! kill -0 "${pid}" 2>/dev/null; then
                set +e
                wait "${pid}"
                rc=$?
                set -e
                m="${SLOT_METHOD[$s]}"
                g="${SELECTED_GPUS[$s]}"
                if (( rc == 0 )); then
                    echo "[$(beijing_now)] DONE   ${m} on GPU ${g} (exit=0)"
                    COMPLETED_TASKS+=("${m}")
                else
                    echo "[$(beijing_now)] FAILED ${m} on GPU ${g} (exit=${rc}) -> see ${SLOT_LOG[$s]}" >&2
                    FAILED_TASKS+=("${m}(rc=${rc})")
                fi
                SLOT_PID[$s]=""
                SLOT_METHOD[$s]=""
                SLOT_LOG[$s]=""
                running_count=$(( running_count - 1 ))
            fi
        done

        # 2. Fill idle slots with queued tasks
        for (( s=0; s<NUM_SLOTS; s++ )); do
            if (( next_idx >= total_tasks )); then
                break
            fi
            if [[ -z "${SLOT_PID[$s]}" ]]; then
                launch_task_on_slot "${s}" "${METHODS[$next_idx]}"
                next_idx=$(( next_idx + 1 ))
                running_count=$(( running_count + 1 ))
            fi
        done

        if (( running_count > 0 )); then
            sleep "${POLL_INTERVAL_SEC}"
        fi
    done
fi

# ---- Aggregate comparison report ----
"${PYTHON_BIN}" - "${SUMMARY_DIR}" "${REPORT_PATH}" "${DATASET}" "${SEED}" "${METHODS_CSV}" <<'PYEOF'
import json
import os
import sys

summary_dir, report_path, dataset, seed, methods_csv = sys.argv[1:6]
methods = [m.strip() for m in methods_csv.split(',') if m.strip()]

rows = []
for m in methods:
    exp_name = f"{m}_{dataset}_seed{seed}"
    path = os.path.join(summary_dir, f"{exp_name}.json")
    if not os.path.exists(path):
        rows.append((m, '-', '-', '-', '-', '-', '-', '-', 'MISSING'))
        continue
    with open(path, 'r', encoding='utf-8') as f:
        d = json.load(f)
    fmt = lambda v, p=4: f"{v:.{p}f}" if isinstance(v, (int, float)) else "-"
    rows.append((
        d.get('method', m),
        d.get('paradigm', '-'),
        fmt(d.get('best_mdice_model'), 4),
        fmt(d.get('best_mdice_ema'), 4),
        fmt(d.get('best_mdice_primary'), 4),
        fmt(d.get('last_mhd95_model'), 2),
        fmt(d.get('peak_gpu_mem_gb'), 2),
        fmt(d.get('total_train_time_sec'), 1),
        f"{d.get('epochs_completed', 0)}/{d.get('total_epochs', 0)}",
    ))

lines = [
    f"# Ablation Comparison: {dataset} (seed={seed})",
    "",
    "| Method | Paradigm | Best mDice (Model) | Best mDice (EMA) | Primary mDice | Last mHD95 (Model) | Peak GPU Mem (GB) | Train Time (s) | Epochs |",
    "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
]
for r in rows:
    lines.append("| " + " | ".join(r) + " |")

content = "\n".join(lines) + "\n"
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(content)
print("\n" + content)
print(f"Comparison report saved to: {report_path}")
PYEOF

if [[ ${#FAILED_TASKS[@]} -gt 0 ]]; then
    echo "[Summary] Completed: ${COMPLETED_TASKS[*]:-none} | Failed: ${FAILED_TASKS[*]}" >&2
    exit 1
fi
echo "[Summary] All ablation tasks completed successfully: ${COMPLETED_TASKS[*]}"
