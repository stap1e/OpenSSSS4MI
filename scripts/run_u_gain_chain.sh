#!/bin/bash
# ROOT LAUNCHER — U-gain study: where does the unsupervised-term (U) gain
# come from? Thin scheduler over semi/scripts/research_chain_u_gain.sh (which
# runs ONE dataset + seed + a set of blocks). Nothing here starts training
# unless you pick a profile and run it.
#
# Usage:
#   bash scripts/run_u_gain_chain.sh <GPU_ID> [profile] [seed ...]
# profiles (default: core):
#   list       print every arm's command; no GPU, no training
#   core       FLARE10  ref + dose + timing                 17 arms per seed
#   mechanism  FLARE10  quantity (4 arms, per seed) + source + routing + pool
#              (19 arms, first seed only)
#   gt         FLARE10 gt block (2 arms), plus SYP2 instrumented with blocks
#              ref timing source routing gt (27 arms; its real unlabeled data
#              carry ground truth)
#   transfer   FLARE5 + FLARE20 reference arms (gain vs labelled-set size)
#   noise      the three reference arms run AGAIN (replicate r2, same seeds):
#              the run-to-run noise floor every contrast has to beat
#   all        everything above, in this order: per seed the core block then
#              its replicate (so the noise floor is known first), then
#              mechanism, gt, transfer. 138 runs ~= 860 GPU-h (5 weeks, one GPU)
# default seeds: 1026 2026 1024  (the gt profile uses the first seed for SYP2)
#
# Queue gate (2026-12-10): every arm is gated by the Research Task SGDyna
# experiment registry (semi/experiments/sgdyna/registry.py; the chain asks
# `registry.py may-run` right before a launch and the trainer refuses a paused
# arm). Arms paused there are skipped by these profiles too. As of 15:35 that
# is quantity on seeds 2026 / 1024, the SYP2 set and the transfer set; the
# queue itself is driven by scripts/run_sgdyna_queue.sh. See the amendment of
# 2026-12-10 in semi/experiments/docs/05_u_gain_design.md.
#
# Cost (FLARE10, validation every 2 epochs from epoch 0): ~6.3 h per run, so
#   core      = 17 arms x 3 seeds = 51 runs  ~= 320 GPU-h (13 days on one GPU)
#   mechanism = quantity 4 arms x 3 seeds + 19 arms x 1 seed = 31 runs  ~= 195 GPU-h
#   gt        = 29 runs (2 FLARE10 + 27 SYP2)  ~= 170 GPU-h
#   transfer  = 3 arms x 2 settings x 3 seeds ~= 115 GPU-h
#   noise     = 3 arms x 3 seeds          ~=  57 GPU-h
#
# Preview and validate WITHOUT training:
#   bash scripts/run_u_gain_chain.sh 5 list                   # commands only
#   U_GAIN_DRY_RUN=1 bash scripts/run_u_gain_chain.sh 5 all   # zero iterations
# Launch inside tmux (lab<gpu> convention), e.g.:
#   tmux new-session -d -s lab5 'cd /path/to/OpenSSSS4MI && bash scripts/run_u_gain_chain.sh 5 core 2>&1 | tee -a semi/logs/u_gain_gpu5.log'
#
# Data workers are pinned to the GPU-local NUMA node; on a saturated node
# override it when research_common.sh warns: RESEARCH_CPU_NODE=0
set -uo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
GPU="${1:?usage: run_u_gain_chain.sh <GPU_ID> [profile] [seed ...]}"
PROFILE="${2:-core}"
shift 2 2>/dev/null || shift $#
SEEDS=("$@")
(( ${#SEEDS[@]} )) || SEEDS=(1026 2026 1024)

export RESEARCH_GPU="${GPU}" CHAIN_GPU="${GPU}"
export RESEARCH_FORBIDDEN_GPUS=''   # GPU6's old ablation chain self-terminated
                                  # on 2026-11-19; user authorized these GPUs.
export RESEARCH_CKPT_ROOT="${RESEARCH_CKPT_ROOT:-${OPENSSSS_CKPT:-$PWD/checkpoints}/TM_Mechanism_V2}"
export SEMIORGAN_CACHE_GB="${SEMIORGAN_CACHE_GB:-20}"
export U_GAIN_MECH_SEED="${SEEDS[0]}"   # the one seed that runs source / routing / pool
PY=python

DRY="${U_GAIN_DRY_RUN:-0}"
FLAG="${RESEARCH_CKPT_ROOT}/results_summary/.u_gain_${PROFILE}_gpu${GPU}_complete"
FAILED=0
chain() { bash semi/scripts/research_chain_u_gain.sh "${GPU}" "$@" || FAILED=1; }
core_seed()  { chain FLARE10 "$1" ref dose timing; }
noise_seed() { U_GAIN_REPLICA=r2 bash semi/scripts/research_chain_u_gain.sh "${GPU}" FLARE10 "$1" ref || FAILED=1; }
core()       { local s; for s in "${SEEDS[@]}"; do core_seed "${s}"; done; }
noise()      { local s; for s in "${SEEDS[@]}"; do noise_seed "${s}"; done; }
# source / routing / pool are single-seed: the first seed only (2026-12-10);
# quantity is per seed. The chain script drops them for any other seed, so a
# launcher started before this change needs no restart.
mechanism()  { local s; for s in "${SEEDS[@]}"; do
                 if [ "${s}" = "${U_GAIN_MECH_SEED}" ]; then
                     chain FLARE10 "${s}" quantity source routing pool
                 else
                     chain FLARE10 "${s}" quantity
                 fi; done; }
gt()         { chain FLARE10 "${SEEDS[0]}" gt
               chain SYP2 "${SEEDS[0]}" ref timing source routing gt; }
transfer()  { local s; for s in "${SEEDS[@]}"; do chain FLARE5 "${s}" ref; chain FLARE20 "${s}" ref; done; }
# `all` runs the reference arms and their replicates first (the noise floor is
# known before any contrast is read), then the mechanism blocks, gt, transfer.
all()       { local s; for s in "${SEEDS[@]}"; do core_seed "${s}"; noise_seed "${s}"; done
              mechanism; gt; transfer; }
record()    { "${PY}" semi/experiments/record_u_gain.py --root "${RESEARCH_CKPT_ROOT}" \
                 || echo "[u-gain] experiment record refresh failed (non-fatal)"; }

case "${PROFILE}" in
    list)
        export U_GAIN_PRINT=1
        echo "=== FLARE10 (per seed) ==="; chain FLARE10 1026 ref dose timing quantity source routing pool gt
        echo "=== SYP2 (first seed) ===";   chain SYP2 1026 ref timing source routing gt
        echo "=== FLARE5 / FLARE20 (per seed) ==="; chain FLARE5 1026 ref; chain FLARE20 1026 ref
        exit 0 ;;
    core|mechanism|gt|transfer|noise|all) ;;
    *) echo "unknown profile '${PROFILE}' (list|core|mechanism|gt|transfer|noise|all)" >&2; exit 2 ;;
esac

echo "########## U-gain study | profile=${PROFILE} gpu=${GPU} seeds=${SEEDS[*]} | $(date '+%F %T') ##########"
if [ "${DRY}" = 1 ]; then
    # zero-iteration validation of every command into a throwaway root
    export U_GAIN_DRY_ROOT="${U_GAIN_DRY_ROOT:-${TMPDIR:-/tmp}/u_gain_dryrun_$(date +%H%M%S)_gpu${GPU}}"
    echo "DRY RUN: --dry_run on every arm, checkpoint root ${U_GAIN_DRY_ROOT}"
else
    rm -f "${FLAG}"
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU}" | tr -d ' ')
    if (( used > 2000 )); then
        echo "GPU ${GPU} busy (${used} MiB) — aborting, nothing killed." >&2
        exit 1
    fi
    echo "GPU ${GPU} free (${used} MiB)."
    export U_GAIN_ALLOW_TRAIN=1     # the chain script refuses bare invocations
    echo "writing the initial experiment record (every planned arm, with its description) ..."
    record
fi

case "${PROFILE}" in
    core)      core ;;
    mechanism) mechanism ;;
    gt)        gt ;;
    transfer)  transfer ;;
    noise)     noise ;;
    all)       all ;;
esac

if [ "${DRY}" = 1 ]; then
    n=$(find "${U_GAIN_DRY_ROOT}" -name experiment_summary.json 2>/dev/null | wc -l)
    echo "########## DRY RUN done $(date '+%F %T'): ${n} arms validated into ${U_GAIN_DRY_ROOT}; failed chains: ${FAILED} ##########"
    if (( FAILED == 0 )) && [ "${U_GAIN_DRY_KEEP:-0}" != 1 ]; then
        rm -rf "${U_GAIN_DRY_ROOT}" && echo "throwaway root removed"
    fi
    exit $(( FAILED > 0 ))
fi

"${PY}" semi/experiments/collect_research_results.py --root "${RESEARCH_CKPT_ROOT}" || FAILED=1
"${PY}" semi/experiments/analyze_u_gain.py --root "${RESEARCH_CKPT_ROOT}" --plots \
    --out "${RESEARCH_CKPT_ROOT}/results_summary" || FAILED=1
record || FAILED=1                  # final state of the detailed record
if (( FAILED == 0 )); then
    touch "${FLAG}"
    echo "########## U-gain ${PROFILE} finished $(date '+%F %T') ##########"
else
    rm -f "${FLAG}"
    echo "########## U-gain ${PROFILE} INCOMPLETE $(date '+%F %T'): at least one chain reported a failed run; no completion flag. Re-run to resume. ##########"
fi
