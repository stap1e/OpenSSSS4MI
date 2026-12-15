#!/bin/bash
# U-gain chain: WHERE does the unsupervised-term gain come from? ONE dataset +
# seed per invocation. Every arm differs from the reference arms (lu0.1, lu1.0)
# in exactly ONE knob; the labelled loss, AdamW, EMA and CE+Dice are untouched.
#
# Blocks (default: ref dose timing):
#   ref       lu0_nofwd (supervised-only floor), lu0.1 (FixMatch), lu1.0 (TMV2)
#   dose      lambda_u in {0.03 0.3 0.5 2 4 8}                 -> dose-response
#   timing    lambda_u=1.0 inside a window, 0.1 outside        -> WHEN it is made
#             disjoint windows [0,.1) [.1,.3) [.3,.5) [.5,.7) [.7,1]
#             cumulative  windows [0,.3) [0,.7) [.3,1)
#   quantity  soft gates (gaussian, linear), norm=selected
#   source    teacher {student, frozen@10%, frozen@25%}, sham targets
#             {permute_batch, spatial_roll}, student view weak
#   routing   U on {non_mastered, mastered, small organs only, big organs
#             excluded}, class-balanced {all, fg}, boundary {erode, band only}
#   pool      unique unlabeled volumes {10 50 200}; U on the labelled cases
#             only (teacher targets / ground-truth targets)
#   gt        arms needing ground truth for the U pool: teacher pseudo-labels
#             with GT-verified quality, and an oracle (true labels as targets)
#   source / routing / pool run on ONE seed only (U_GAIN_MECH_SEED, default
#   1026); quantity is per seed.
#
# Replicates: U_GAIN_REPLICA=r2 (see below).
# Modes (no training):
#   U_GAIN_PRINT=1     print every arm's command and exit
#   U_GAIN_DRY_RUN=1   run every arm with --dry_run (zero iterations) into a
#                      throwaway root: validates the whole matrix end to end
#   U_GAIN_SMOKE_ARGS="..."  append these trainer flags to every arm (e.g.
#                      "--max_iterations 2 --max_epochs 1") and use a throwaway
#                      root: real iterations AND the after-run record refresh
#
# Usage: bash semi/scripts/research_chain_u_gain.sh <GPU> <CLI_DATASET> <SEED> [blocks...]
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/research_chain_lib.sh"

CHAIN_GPU="${1:-${CHAIN_GPU}}"
CLI="${2:-FLARE10}"
SEED="${3:-1026}"
shift 3 2>/dev/null || shift $#
BLOCKS=("$@")
(( ${#BLOCKS[@]} )) || BLOCKS=(ref dose timing)

# In the per-seed mechanism chain (quantity source routing pool) the blocks
# source / routing / pool are single-seed (2026-12-10): only U_GAIN_MECH_SEED
# (default 1026) runs them; quantity is per seed. A launcher that still asks
# for the whole set on another seed (one started before this change) has them
# dropped here, so it needs no restart. Any other request is honoured as
# written (other tools read single blocks in list mode).
MECH_SEED="${U_GAIN_MECH_SEED:-1026}"
if [ "${SEED}" != "${MECH_SEED}" ] && [ "${BLOCKS[*]}" = "quantity source routing pool" ]; then
    echo "[chain] SKIP source / routing / pool on seed ${SEED}: single-seed blocks, run on seed ${MECH_SEED} only"
    BLOCKS=(quantity)
fi

PRINT="${U_GAIN_PRINT:-0}"
DRY="${U_GAIN_DRY_RUN:-0}"
EXTRA=()
# U_GAIN_SMOKE_ARGS="--max_iterations 2 --max_epochs 1 ..." appends trainer
# flags to every arm and redirects everything into a throwaway root: a few
# real iterations per arm, so the whole path (arm -> summary -> record
# refresh) can be exercised in minutes. Never combines with the real root.
SMOKE_ARGS="${U_GAIN_SMOKE_ARGS:-}"
if [ "${DRY}" = 1 ] || [ -n "${SMOKE_ARGS}" ]; then
    CHAIN_ROOT="${U_GAIN_DRY_ROOT:-${TMPDIR:-/tmp}/u_gain_dryrun_$$_${DRY}${SMOKE_ARGS:+_smoke}}"
fi
EXTRA=()
[ "${DRY}" = 1 ] && EXTRA+=(--dry_run)
# shellcheck disable=SC2206
[ -n "${SMOKE_ARGS}" ] && EXTRA+=(${SMOKE_ARGS})    # word splitting is intended
# Dead-man's switch: a bare invocation of this script must never start full
# training on a shared GPU by accident (2026-11-30: a naming check that forgot
# U_GAIN_PRINT=1 launched a real run next to a production one). Only the root
# launcher grants training.
if [ "${PRINT}" != 1 ] && [ "${DRY}" != 1 ] && [ "${U_GAIN_ALLOW_TRAIN:-0}" != 1 ]; then
    echo "[u_gain] REFUSED: this chain would start FULL training on cuda:${CHAIN_GPU}." >&2
    echo "[u_gain]   launch profiles via scripts/run_u_gain_chain.sh <gpu> <profile>," >&2
    echo "[u_gain]   preview with U_GAIN_PRINT=1, validate with U_GAIN_DRY_RUN=1." >&2
    exit 2
fi

ENTRY="semi/experiments/train_u_gain.py"
chain_header "u-gain ${CLI} seed${SEED} blocks=${BLOCKS[*]}"

read -r EPOCHS BS DS LABEL <<<"$(chain_proto "${CLI}")"
has() { local b; for b in "${BLOCKS[@]}"; do [ "${b}" = "$1" ] && return 0; done; return 1; }

# Validation cadence from epoch 0: FLARE/AMOS have 75/150 long epochs, Synapse
# 3000 tiny ones (validating every epoch there would dominate the run time).
case "${CLI}" in SYP*) VAL_EVERY=25 ;; *) VAL_EVERY=2 ;; esac
F10=$((EPOCHS * 10 / 100)); F25=$((EPOCHS * 25 / 100))

# Where ground truth exists for the "unlabeled" pool:
#   Synapse  : the real unlabeled h5 carry labels
#   FLARE5/10: labelled-list cases NOT used as labelled (absent from val) form
#              an in-domain hidden-label pool
#   others   : none (gt block is skipped)
case "${CLI}" in
    SYP*)           GT_POOL=(--u_gt_diagnostic); POOLS=(2 7) ;;
    FLARE5|FLARE10) GT_POOL=(--u_names_from train_l_hidden --u_gt_diagnostic); POOLS=(10 50 200) ;;
    *)              GT_POOL=(); POOLS=(10 50 200) ;;
esac
# Foreground class ids (1-based, see utils/classes.py): small / hard structures
# vs large / easy ones, used only by the routing block.
case "${DS}" in
    flare22) SMALL_IDS="4,6,7,8,9,10,12"       BIG_IDS="1,2,3,5,11,13" ;;
    synapse) SMALL_IDS="4,5,9,10,11,12,13"     BIG_IDS="1,2,3,6,7,8" ;;
    amos)    SMALL_IDS="4,5,9,10,11,12,13,14,15" BIG_IDS="1,2,3,6,7,8" ;;
    *)       SMALL_IDS=""                      BIG_IDS="" ;;
esac

DIAG=(--val_start_frac 0 --val_every "${VAL_EVERY}" --log_u_diag_every 25
      --log_grad_split_every 100 --train_eval_max_cases 3 --schedule_record_every 1000000)
base=(--cli_dataset "${CLI}" --seed "${SEED}" --checkpoint_path "${CHAIN_ROOT}"
      "${RESEARCH_TRIGGER_ARGS[@]}" --loss_u_mode fixed "${DIAG[@]}")

# U_GAIN_REPLICA=r2 appends that suffix to every variant name: the SAME seed
# and settings are run again as an independent replicate. The training loop is
# not bit-reproducible (two identical runs differ from iteration 1 on), so the
# spread of replicates is the noise floor every contrast has to beat.
run() { # <variant> [arm args...]   (dir == exp, one prefix)
    local variant="$1${U_GAIN_REPLICA:+_${U_GAIN_REPLICA}}"; shift
    local exp="ug_${CLI}_s${SEED}_${variant}"
    if [ "${PRINT}" = 1 ]; then      # the FULL command, exactly as it would run
        printf '%-22s %s %s %s --exp %s %s\n' "${variant}" "${ENTRY}" "${base[*]}" \
            "${EXTRA[*]:-}" "${exp}" "$*"
        return 0
    fi
    # Research Task SGDyna (2026-12-10): the EFFECTIVE task list is the experiment
    # registry (results/structured_gradient_dynamics/SGDYNA_EXPERIMENT_REGISTRY.yaml).
    # It is re-read here, right before the launch, so a launcher that started earlier
    # (old plan in memory) can no longer claim a paused, conditional or completed
    # arm; the trainer itself repeats the check. Dry / smoke runs use a throwaway
    # root and are not gated.
    if [ -z "${U_GAIN_DRY_ROOT:-}" ] && ! "${RESEARCH_PY}" \
            "${RESEARCH_PROJECT_ROOT}/semi/experiments/sgdyna/registry.py" \
            may-run --exp "${exp}" > /dev/null 2>&1; then
        echo "[chain] SKIP (SGDyna registry: not runnable): ugain ${CLI} s${SEED} ${variant} -> ${exp}"
        return 0
    fi
    chain_run "ugain ${CLI} s${SEED} ${variant}" \
        "$(chain_run_dir train_u_gain "${CLI}" "${SEED}" "${exp}")" completed -- \
        "${ENTRY}" "${base[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --exp "${exp}" "$@"
}
# Keep the detailed experiment record current: one regeneration after every
# arm (description + status + results of all planned runs -> results_summary/
# u_gain_experiment_record.{md,csv}). The record never launches anything: it
# reads the arm catalog from this script's list mode.
chain_after_run() {
    [ "${PRINT}" = 1 ] && return 0
    [ "${DRY}" = 1 ] && return 0
    "${RESEARCH_PY}" "${RESEARCH_PROJECT_ROOT}/semi/experiments/record_u_gain.py" \
        --root "${CHAIN_ROOT}" || echo "[chain] record refresh failed (non-fatal)"
}

win() { # <a> <b>: lambda_u = 1.0 inside [a, b), 0.1 outside
    run "win_$1_$2" --loss_u_weight 0.1 --loss_u_schedule window \
        --u_schedule_hi 1.0 --u_schedule_bounds "$1:$2"
}

# ---- ref: what every comparison is against --------------------------------
if has ref; then
    run lu0_nofwd --loss_u_weight 0 --u_forward_min_weight 0.5
    run lu0.1     --loss_u_weight 0.1
    run lu1.0     --loss_u_weight 1.0
fi
# ---- dose: more U, or a specific level? -----------------------------------
if has dose; then
    for w in 0.03 0.3 0.5 2 4 8; do run "lu${w}" --loss_u_weight "${w}"; done
fi
# ---- timing: when is the gain made? ---------------------------------------
if has timing; then
    win 0 0.1; win 0.1 0.3; win 0.3 0.5; win 0.5 0.7; win 0.7 1.0   # disjoint
    win 0 0.3; win 0 0.7; win 0.3 1.0                           # cumulative
fi
# ---- quantity: effective mass vs pseudo-label quality ---------------------
# 2026-12-09: the tau sweep {0.5 0.7 0.9 0.99}, the matched-mass pairs
# (2.0,0.99) (0.5,0.9) and keep_frac {0.1 0.5} were dropped after their
# seed-1026 runs; no other seed runs them.
if has quantity; then
    run soft_gauss --u_select_mode gaussian --u_select_sigma 0.1
    run soft_lin   --u_select_mode linear   --u_select_sigma 0.1
    run normsel_0.1 --loss_u_weight 0.1 --u_norm selected
    run normsel_1.0 --loss_u_weight 1.0 --u_norm selected
fi
# ---- source: who makes the targets, and what they point at ----------------
if has source; then
    run teacher_student --u_teacher student
    run frozen_f10 --u_teacher frozen --u_freeze_epoch "${F10}"
    run frozen_f25 --u_teacher frozen --u_freeze_epoch "${F25}"
    run sham_perm --u_targets permute_batch
    run sham_roll --u_targets spatial_roll
    run view_weak --u_student_view weak
fi
# ---- routing: which classes / voxels carry the gain ------------------------
if has routing; then
    run route_nonmastered --u_class_mode non_mastered
    run route_mastered    --u_class_mode mastered
    if [ -n "${SMALL_IDS}" ]; then
        run route_small --u_class_mode only    --u_class_names "${SMALL_IDS}"
        run route_nobig --u_class_mode exclude --u_class_names "${BIG_IDS}"
    else
        echo "[chain] SKIP route_small / route_nobig: no class split defined for ${DS}"
    fi
    run balance    --u_balance inverse_frequency
    run balance_fg --u_balance inverse_frequency_fg
    run core_erode1 --u_boundary_mode erode --u_boundary_radius 1
    run band_only1  --u_boundary_mode boundary_only --u_boundary_radius 1
fi
# ---- pool: how much and which unlabeled data -------------------------------
if has pool; then
    # SGDyna (2026-12-10): the real train_u list is SORTED (Case_00001 ...), so
    # pool200 takes a fixed-seed case-level random sample of 200 volumes instead
    # of the sorted first 200 (recorded in the SGDyna results directory).
    for k in "${POOLS[@]}"; do
        if [ "${k}" = 200 ]; then
            run "pool${k}" --u_pool_size "${k}" --u_pool_sample random --u_pool_seed "${SEED}"
        else
            run "pool${k}" --u_pool_size "${k}"
        fi
    done
    run uonL_teacher --u_names_from train_l
    run uonL_gt      --u_names_from train_l --u_gt_diagnostic --u_targets gt
fi
# ---- gt: arms that need ground truth for the U pool ------------------------
if has gt; then
    if (( ${#GT_POOL[@]} )); then
        # teacher targets on a GT-labelled pool: GT-verified pseudo-label quality
        run gt_teacher "${GT_POOL[@]}"
        # true labels as U targets: the information upper bound of that pool
        run gt_oracle "${GT_POOL[@]}" --u_targets gt
    else
        echo "[chain] SKIP gt block: no ground truth available for the ${CLI} unlabeled pool"
    fi
fi

if [ "${PRINT}" = 1 ]; then
    exit 0
fi
chain_footer
chain_collect
