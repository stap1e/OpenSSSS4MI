#!/bin/bash
# research_chain_lib.sh — shared machinery for the research experiment chains.
# Sourced by research_chain_{phase1,probes,phase4}.sh and the two root
# launchers (scripts/run_research_all_gpu5.sh / _gpu6.sh).
#
# Chain contract:
#   * idempotent: a run whose experiment_summary.json has status "completed"
#     (probes: "probe_complete"; grad probes: grad_probe_summary.json exists)
#     is SKIPPED, so a crashed chain can simply be re-launched;
#   * an interrupted run (dir exists, no completed summary) is continued with
#     --resume (research checkpoints carry RNG state);
#   * a failed run is logged and the chain CONTINUES (failures recorded in
#     CHAIN_FAILED and in the ledger);
#   * GPU occupancy guard runs once per chain; we never kill anything.
set -uo pipefail

RESEARCH_CHAIN_LIB_LOADED=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=research_common.sh
source "${SCRIPT_DIR}/research_common.sh"

CHAIN_GPU="${CHAIN_GPU:-${RESEARCH_GPU:-0}}"
CHAIN_NUMA="$(research_numa_prefix "${CHAIN_GPU}")"
CHAIN_N=0
CHAIN_FAILED=()
CHAIN_SKIPPED=()
CHAIN_ROOT="${RESEARCH_CKPT_ROOT:-${OPENSSSS_CKPT:-$PWD/checkpoints}/TM_Mechanism_V2}"

chain_header() {
    echo "############################################################"
    echo "# research chain: $* "
    echo "# gpu=${CHAIN_GPU} root=${CHAIN_ROOT}"
    echo "# started: $(date '+%F %T')"
    echo "############################################################"
}

# Per-dataset protocol table: <epochs> <batch_size> <cfg_dataset> <labelnum>
# (must mirror configs/*.yaml + utils/datasets.py DATASET_CONFIGS)
chain_proto() {
    case "$1" in
        FLARE5)  echo "75 4 flare22 5" ;;
        FLARE10) echo "75 4 flare22 10" ;;
        FLARE20) echo "75 4 flare22 20" ;;
        SYP2)    echo "3000 2 synapse 2" ;;
        SYP1)    echo "3000 1 synapse 1" ;;
        AMOS240) echo "150 4 amos 240" ;;
        *) echo "UNKNOWN_DATASET_$1" ; return 1 ;;
    esac
}

# chain_run_dir <entry> <cli_dataset> <seed> <exp>
chain_run_dir() {
    local entry="$1" cli="$2" seed="$3" exp="$4"
    local proto
    proto="$(chain_proto "${cli}")" || return 1
    read -r epochs bs ds label <<<"${proto}"
    echo "${CHAIN_ROOT}/${entry}/Ep${epochs}bs${bs}_${ds}_seed${seed}_label${label}/thresh0.95_${exp}"
}

# chain_done <dir> [expected_status=completed]
chain_done() {
    local dir="$1" want="${2:-completed}"
    [ -f "${dir}/experiment_summary.json" ] \
        && grep -q "\"status\": \"${want}\"" "${dir}/experiment_summary.json"
}

# chain_resume_flag <dir> -> echoes --resume iff the dir already exists
chain_resume_flag() {
    [ -d "$1" ] && echo '--resume' || true
}

# chain_run <desc> <dir> <done_status|file:...> -- <python> <args...>
chain_run() {
    local desc="$1" dir="$2" done_spec="$3"; shift 3
    [ "${1:-}" = "--" ] && shift
    CHAIN_N=$((CHAIN_N + 1))
    local done_ok=0
    case "${done_spec}" in
        file:*) [ -f "${done_spec#file:}" ] && done_ok=1 ;;
        *) chain_done "${dir}" "${done_spec}" && done_ok=1 ;;
    esac
    echo "============================================================"
    if (( done_ok )); then
        echo "[chain] (#${CHAIN_N}) SKIP (already done): ${desc}"
        CHAIN_SKIPPED+=("${desc}")
        return 0
    fi
    # One writer per run dir: two chains may legitimately queue the SAME run
    # (e.g. the randtime arms are queued on GPU5 and GPU6). The second one to
    # get there must not start a duplicate while the first is still training
    # it. The lock holds the chain script's own PID; a dead holder is stale.
    local lock="${dir}/.chain_running" holder
    if [[ -f "${lock}" ]]; then
        holder="$(cat "${lock}" 2>/dev/null || true)"
        if [[ -n "${holder}" ]] && ps -p "${holder}" > /dev/null 2>&1; then
            echo "============================================================"
            echo "[chain] (#${CHAIN_N}) SKIP (another chain, pid ${holder}, is training it): ${desc}"
            CHAIN_SKIPPED+=("${desc}")
            return 0
        fi
        rm -f "${lock}"
    fi
    # ALWAYS pass --resume for unattended chains: for a fresh dir (no
    # latest.pth) it is a no-op equivalent to a clean start; for an existing
    # dir it continues instead of refusing (the 11-19/11-20 fast-fail class
    # died here). Fresh-dir safety is preserved by the deterministic exp
    # names the chains themselves generate.
    local resume=(--resume)
    echo "[chain] (#${CHAIN_N}) START ${desc}"
    echo "[chain] dir=${dir}"
    echo "[chain] time=$(date '+%F %T') cmd=${*} ${resume[*]:+${resume[*]}}"
    mkdir -p "${dir}" && echo "$$" > "${lock}"
    if CUDA_VISIBLE_DEVICES="${CHAIN_GPU}" ${CHAIN_NUMA} "${RESEARCH_PY}" "$@" \
            --device "cuda:${CHAIN_GPU}" "${resume[@]}"; then
        echo "[chain] (#${CHAIN_N}) END-OK ${desc} $(date '+%F %T')"
    else
        echo "[chain] (#${CHAIN_N}) FAILED (chain continues) ${desc} $(date '+%F %T')"
        CHAIN_FAILED+=("${desc}")
    fi
    [[ "$(cat "${lock}" 2>/dev/null)" = "$$" ]] && rm -f "${lock}"
    # A chain may define chain_after_run <desc> to refresh its own records
    # after every finished arm (skipped arms fire nothing).
    if declare -F chain_after_run >/dev/null 2>&1; then
        chain_after_run "${desc}" || echo "[chain] after-run hook failed (non-fatal)"
    fi
}

chain_footer() {
    echo "############################################################"
    echo "# chain finished: $(date '+%F %T'); runs=${CHAIN_N} failed=${#CHAIN_FAILED[@]} skipped=${#CHAIN_SKIPPED[@]}"
    (( ${#CHAIN_FAILED[@]} )) && printf '# FAILED: %s\n' "${CHAIN_FAILED[@]}"
    echo "############################################################"
}

chain_collect() {
    echo "[chain] refreshing result tables ..."
    "${RESEARCH_PY}" "${RESEARCH_PROJECT_ROOT}/semi/experiments/collect_research_results.py" \
        --root "${CHAIN_ROOT}" || echo "[chain] collector failed (non-fatal)"
    # Last statement of every chain script -> the script's exit status. A chain
    # that logged failures must not report success: the 2026-11-26 GPU6 chain
    # "completed" (flag touched) with I_budget interrupted and J never started.
    (( ${#CHAIN_FAILED[@]} == 0 ))
}
