#!/bin/bash
# ---- ensure a writable TMPDIR (torch DataLoader multiprocessing / resource_sharer need it) ----
# /tmp on the root fs can fill up and wedge DataLoader workers; prefer /data.
for _d in /data/lhy_data/tmp /var/tmp /tmp; do
    mkdir -p "$_d" 2>/dev/null || continue
    if [[ -d "$_d" && -w "$_d" ]]; then
        export TMPDIR="$_d" TEMP="$_d" TMP="$_d"
        echo "TMPDIR = ${_d}"
        break
    fi
done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
set -euo pipefail

GPUID="${1:-5}"
# ---- NUMA locality binding: keep each process on its GPU's local node ----
# GPU 0/1/2/3 -> NUMA node 0 (CPUs 0-31,64-95)
# GPU 4/5/6/7 -> NUMA node 1 (CPUs 32-63,96-127)   [see: nvidia-smi topo -m]
# Prefer numactl (cpu+mem bind); fall back to taskset (cpu affinity) if absent.
BIND_PREFIX=""
gpu_digit="${GPUID//[^0-9]/}"   # keep only digits (handles "5" or "cuda:5")
case "${gpu_digit}" in
    0|1|2|3) NUMACTL_NODE=0; NODE_CPUS="0-31,64-95" ;;
    4|5|6|7) NUMACTL_NODE=1; NODE_CPUS="32-63,96-127" ;;
    *)       NUMACTL_NODE=""; NODE_CPUS="" ;;
esac
if [[ -n "${NUMACTL_NODE}" ]]; then
    if command -v numactl >/dev/null 2>&1; then
        BIND_PREFIX="numactl --cpunodebind=${NUMACTL_NODE} --membind=${NUMACTL_NODE}"
        echo "NUMA bind: GPU ${GPUID} -> node ${NUMACTL_NODE} (numactl)"
    elif command -v taskset >/dev/null 2>&1; then
        BIND_PREFIX="taskset -c ${NODE_CPUS}"
        echo "NUMA bind: GPU ${GPUID} -> node ${NUMACTL_NODE} (taskset -c ${NODE_CPUS})"
    else
        echo "NUMA bind: skipped for GPU ${GPUID} (neither numactl nor taskset found)"
    fi
else
    echo "NUMA bind: skipped for GPU ${GPUID} (no 0-7 mapping)"
fi
CHECKPOINT_PATH="${2:-/data/lhy_data/SemiGen/checkpoints/FLARE_NEW}"
SEED=(1024 2026 2027) # 2026, 2027, 1024
METHOD="FixMatch"
DATASETS=("FLARE20" "FLARE10")
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BEIJING_TZ="Asia/Shanghai"
beijing_date() {
    TZ="${BEIJING_TZ}" date "$@"
}
beijing_file_mtime() {
    local file_path="$1"
    local mtime
    mtime="$(stat -c '%Y' "${file_path}" 2>/dev/null || true)"
    if [[ -n "${mtime}" ]]; then
        beijing_date -d "@${mtime}" '+%Y-%m-%d %H:%M:%S'
    else
        echo 'unknown'
    fi
}
METHOD_FILE="${PROJECT_ROOT}/semi/${METHOD}.py"
METHOD_ENTRY="semi/${METHOD}.py"
RUN_STAMP_DIR="${CHECKPOINT_PATH}/run_stamp_logs/${METHOD}"

print_run_stamp() {
    local dataset="$1"
    local exp_name="$2"
    local run_time git_hash code_stamp run_stamp_log hostname pid
    run_time="$(beijing_date '+%Y-%m-%d %H:%M:%S')"
    hostname="$(hostname 2>/dev/null || echo 'unknown')"
    pid="$$"
    git_hash="$(git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || true)"
    code_stamp="$(beijing_file_mtime "${METHOD_FILE}")"
    run_stamp_log="${RUN_STAMP_DIR}/${exp_name}.log"
    mkdir -p "${RUN_STAMP_DIR}"

    {
        echo "========================================"
        echo "Run Time (Beijing): ${run_time}"
        echo "Hostname: ${hostname}"
        echo "PID: ${pid}"
        echo "Method: ${METHOD}"
        echo "Dataset: ${dataset}"
        echo "Exp: ${exp_name}"
        echo "CUDA_VISIBLE_DEVICES: ${GPUID}"
        echo "Checkpoint Root: ${CHECKPOINT_PATH}"
        if [[ -n "${git_hash}" ]]; then
            echo "Git Commit: ${git_hash}"
        else
            echo "Git Commit: unavailable"
        fi
        echo "Code Stamp (Beijing): ${code_stamp}"
        echo "Method File: ${METHOD_FILE}"
        echo "========================================"
    } | tee -a "${run_stamp_log}"
}

run_train() {
    local dataset="$1"
    local seed="$2"
    local exp_name="${METHOD}_${dataset}_seed${seed}"

    echo "========================================"
    echo "Start training: ${dataset}"
    echo "GPU: ${GPUID}"
    echo "Seed: ${seed}"
    echo "Exp: ${exp_name}"
    echo "Checkpoint Root: ${CHECKPOINT_PATH}"
    echo "========================================"
    print_run_stamp "${dataset}" "${exp_name}"

    CUDA_VISIBLE_DEVICES="${GPUID}" ${BIND_PREFIX} python "${METHOD_ENTRY}" \
        --cli_dataset "${dataset}" \
        --seed "${seed}" \
        --exp "${exp_name}" \
        --device "cuda:${GPUID}" \
        --checkpoint_path "${CHECKPOINT_PATH}"

    echo "Finished training: ${dataset}"
}

for seed in "${SEED[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        run_train "${dataset}" "${seed}"
    done
done

echo "All ${METHOD} runs completed."
