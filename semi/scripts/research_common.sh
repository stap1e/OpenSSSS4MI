#!/bin/bash
# research_common.sh — shared guards for all research_* launchers.
# Sourced, not executed. Contract (task book §7):
#   * RUN_MODE=print (default): echo commands only, never start training;
#   * RUN_MODE=smoke: run with strict safety caps (--max_iterations 2 etc.);
#   * RUN_MODE=train: full run (user-invoked only);
#   * default GPU is NOT 6 (protected: ablation chain family); occupancy check
#     via nvidia-smi fails immediately — we never kill anything;
#   * explicit --loss_u_weight on every training command;
#   * isolated output root, never inside TMV2_ablation / V2_1 / V2_2 /
#     FLARE_NEW / Ablation0 families;
#   * python env preserved (conda env 'new' — torch 2.9.1+cu130).

RESEARCH_PY="${RESEARCH_PY:-python}"
RESEARCH_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESEARCH_CKPT_ROOT="${RESEARCH_CKPT_ROOT:-${OPENSSSS_CKPT:-$PWD/checkpoints}/TM_Mechanism_V2}"
RESEARCH_RUN_MODE="${RUN_MODE:-print}"
RESEARCH_GPU="${RESEARCH_GPU:-0}"
RESEARCH_FORBIDDEN_GPUS="${RESEARCH_FORBIDDEN_GPUS:-6}"   # ablation-chain GPU
RESEARCH_GPU_MEM_LIMIT_MIB="${RESEARCH_GPU_MEM_LIMIT_MIB:-2000}"

# ---- writable TMPDIR (DataLoader workers) ----
for _d in /var/tmp /tmp; do
    mkdir -p "$_d" 2>/dev/null || continue
    if [[ -d "$_d" && -w "$_d" ]]; then
        export TMPDIR="$_d" TEMP="$_d" TMP="$_d"
        break
    fi
done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

# SemiOrgan RAM-preload budget (existing knob in utils/efficient.py:165).
# 2026-11-19 incident log: raising this to 64 preloads the unlabeled splits by
# DISK size, but h5 volumes decompress 2-3x in RAM -> AMOS hit 134 GB anon-RSS
# and the user-slice cgroup OOM-killed it (dmesg 15:15:19). Bare h5 reads are
# only ~0.25 s/volume, so the DEFAULT (16) is correct: labelled splits preload
# (small), unlabeled splits stream through the page cache. Keep both training
# chains at the default unless the cgroup limit is raised.
export SEMIORGAN_CACHE_GB="${SEMIORGAN_CACHE_GB:-16}"

research_guard_gpu() {
    local gpu="$1"
    if [[ ",${RESEARCH_FORBIDDEN_GPUS}," == *",${gpu},"* ]]; then
        echo "[research_common] REFUSING GPU ${gpu}: protected (running ablation family). Override with RESEARCH_FORBIDDEN_GPUS='')." >&2
        return 1
    fi
    local used_mib
    used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" 2>/dev/null | tr -d ' ')
    if [[ -z "$used_mib" ]]; then
        echo "[research_common] WARNING: could not query GPU ${gpu}; proceeding only in print mode." >&2
        [[ "$RESEARCH_RUN_MODE" == "train" || "$RESEARCH_RUN_MODE" == "smoke" ]] && return 1
        return 0
    fi
    if (( used_mib > RESEARCH_GPU_MEM_LIMIT_MIB )); then
        echo "[research_common] GPU ${gpu} busy (${used_mib} MiB used > ${RESEARCH_GPU_MEM_LIMIT_MIB} MiB). NOT killing anything; aborting." >&2
        return 1
    fi
    echo "[research_common] GPU ${gpu} free (${used_mib} MiB used)."
}

research_numa_prefix() {
    local gpu="$1" node="${RESEARCH_CPU_NODE:-}"
    case "$gpu" in 0|1|2|3) node="${node:-0}" ;; 4|5|6|7) node="${node:-1}" ;; esac
    # 2026-11-23 incident: --membind is STRICT — with the GPU5+GPU6 research
    # chains both bound to node 1, the AMOS 132GB preload pinned node 1 to
    # ~3GB free; every h5 page-cache read then forced reclaim/swap inside the
    # node (4-5 s/it, PSI memory full=36%, and one CUDA pin-memory alloc
    # failure killed mm_ref). CPU pinning only: the default memory policy
    # still prefers the local node but may fall back to the other one instead
    # of thrashing.
    # 2026-11-30 incident: CPU pinning to the GPU-local node is only right
    # while that node has memory to spare. With an AMOS 128 GB preload plus
    # page cache saturating node 1 (5% free), the GPU5 chain's data loading ran
    # at 2.30 s/it; the identical 100-iteration run on node 0's CPUs took
    # 0.39 s/it. RESEARCH_CPU_NODE overrides the node; a nearly full one warns.
    if [[ -z "$node" ]]; then
        return 0
    fi
    local total free
    total=$(awk '/MemTotal/{print $4}' "/sys/devices/system/node/node${node}/meminfo" 2>/dev/null)
    free=$(awk '/MemFree/{print $4}' "/sys/devices/system/node/node${node}/meminfo" 2>/dev/null)
    if [[ -n "${total:-}" && -n "${free:-}" ]] && (( free * 10 < total )); then
        echo "[research_common] WARNING: NUMA node ${node} is nearly full ($((free / 1048576)) GB free of $((total / 1048576)) GB); data loading there can be several times slower. Override with RESEARCH_CPU_NODE=<other node> (2026-11-30: 2.30 vs 0.39 s/it)." >&2
    fi
    if command -v numactl >/dev/null 2>&1; then
        echo "numactl --cpunodebind=${node}"
    fi
}

# research_exec <desc> <python entry> [args...] — mode-aware executor.
research_exec() {
    local desc="$1"; shift
    local extra_env=()
    if [[ "$RESEARCH_RUN_MODE" == "smoke" ]]; then
        extra_env+=(--max_iterations 2 --max_epochs 1)
    fi
    echo "========================================"
    echo "[research_common] mode=${RESEARCH_RUN_MODE} :: ${desc}"
    echo "  cmd: ${RESEARCH_PY} $* ${extra_env[*]:+SMOKE:${extra_env[*]}}"
    echo "========================================"
    case "$RESEARCH_RUN_MODE" in
        print) return 0 ;;
        smoke|train)
            if ! research_guard_gpu "${RESEARCH_GPU}"; then
                echo "[research_common] GPU guard failed; aborting this command." >&2
                return 1
            fi
            CUDA_VISIBLE_DEVICES="${RESEARCH_GPU}" $(research_numa_prefix "${RESEARCH_GPU}") \
                "${RESEARCH_PY}" "$@" "${extra_env[@]}" \
                --device "cuda:${RESEARCH_GPU}"
            ;;
        *)
            echo "[research_common] unknown RUN_MODE=${RESEARCH_RUN_MODE}" >&2
            return 2 ;;
    esac
}

# Explicit lambda_u on every research training command (R1 isolation).
RESEARCH_LAMBDA_U="${RESEARCH_LAMBDA_U:-1.0}"

# Common baseline trigger args (match V2_1.sh / TriggerAblation_common.sh).
RESEARCH_TRIGGER_ARGS=(
    --trigger_enter_recall_thresh 0.95
    --trigger_exit_recall_thresh 0.85
    --trigger_conf_thresh 0.95
    --loss_u_mode fixed
    --trigger_patience_iters 5
    --restore_patience_iters 5
    --no_prediction_restore_patience_iters 5
    --trigger_warmup_epochs 10
    --loss_u_weight "${RESEARCH_LAMBDA_U}"
)
