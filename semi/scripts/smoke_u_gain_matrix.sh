#!/bin/bash
# GPU smoke matrix for the U-gain study: every intervention path of
# semi/experiments/train_u_gain.py, 2 training iterations each on REAL data,
# into a throwaway checkpoint root. Complements the CPU tests (which use
# synthetic tensors) and the zero-iteration dry run of the chain (which
# validates commands but runs no iteration).
#
# Usage:  bash semi/scripts/smoke_u_gain_matrix.sh [GPU_ID] [SEED]
#         SMOKE_KEEP=1 ...        keep the throwaway root for inspection
#         SMOKE_ONLY=ref,syp_gt   run only the named arms
# Exit code is non-zero if any arm fails.
#
# The GPU must have ~8 GB free: the smoke runs with batch 2 (a temporary copy
# of configs/flare/flare10.yaml), roughly half the memory of a real run, so it
# can sit next to a production run on the same card without crowding it.
set -uo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"
PY="${RESEARCH_PY:-python}"
G="${1:-1}"
SEED="${2:-1026}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/u_gain_smoke_XXXXXX")"
CK="${WORK}/ckpt"; mkdir -p "${CK}"
Y="${WORK}/flare10_bs2.yaml"
sed -E 's/^batch_size:[[:space:]]*[0-9]+.*$/batch_size: 2   # smoke copy/' \
    "$(python -c 'from utils.datasets import DATASET_CONFIGS as d; print(d["FLARE10"]["config"])')" > "${Y}"
grep -qE '^batch_size: 2([[:space:]]|$)' "${Y}" || { echo "could not derive the batch-2 config" >&2; exit 2; }

TRIG=(--trigger_enter_recall_thresh 0.95 --trigger_exit_recall_thresh 0.85
      --trigger_conf_thresh 0.95 --loss_u_mode fixed --trigger_patience_iters 5
      --restore_patience_iters 5 --no_prediction_restore_patience_iters 5
      --trigger_warmup_epochs 10 --loss_u_weight 1.0)
DIAG=(--device "cuda:${G}" --max_iterations 2 --max_epochs 1 --val_start_frac 0
      --val_every 1 --val_max_cases 2 --log_u_diag_every 1
      --log_grad_split_every 1 --train_eval_max_cases 1 --schedule_record_every 1000000)
n=0; fail=0
rows() { [ -f "$1" ] && tail -n +2 "$1" | wc -l || echo 0; }

arm() { # <name> <dataset> <config or -> [arm args...]
    local name="$1" cli="$2" cfg="$3"; shift 3
    if [ -n "${SMOKE_ONLY:-}" ] && [[ ",${SMOKE_ONLY}," != *",${name},"* ]]; then
        return 0                  # SMOKE_ONLY=ref,syp_route runs a subset
    fi
    n=$((n + 1))
    local cfgargs=(); [ "${cfg}" != "-" ] && cfgargs=(--config "${cfg}")
    local out rc dir files st tb
    out=$("${PY}" semi/experiments/train_u_gain.py --cli_dataset "${cli}" "${cfgargs[@]}" \
          --seed "${SEED}" --checkpoint_path "${CK}" "${TRIG[@]}" "${DIAG[@]}" \
          --exp "sm_${name}" "$@" 2>&1); rc=$?
    dir=$(ls -d "${CK}"/train_u_gain/Ep*/thresh*_sm_"${name}" 2>/dev/null | head -n 1)
    files="-"
    if [ -n "${dir}" ]; then
        files="diag=$(rows "${dir}/u_diagnostics.csv") epoch=$(rows "${dir}/u_epoch_diagnostics.csv") curve=$(rows "${dir}/validation_curve.csv") train=$(rows "${dir}/train_eval_metrics.csv")"
    fi
    st=$(echo "${out}" | grep -oE "'status': '[^']+'" | tail -n 1)
    tb=$(echo "${out}" | grep -c Traceback)
    if [ "${rc}" -eq 0 ] && [ "${tb}" -eq 0 ] && echo "${st}" | grep -q max_iterations \
            && [ "${files}" != "-" ]; then
        echo "OK   ${name}  ${st}  ${files}"
    else
        fail=$((fail + 1))
        echo "FAIL ${name}  rc=${rc} tracebacks=${tb}  ${st}  ${files}"
        echo "${out}" | grep -E 'Traceback|Error|error' -A 12 | tail -n 24 | cut -c1-200
    fi
}

echo "### U-gain smoke matrix on cuda:${G} seed ${SEED}  $(date '+%F %T')  (work dir ${WORK})"
arm ref             FLARE10 "${Y}"
arm lu0_nofwd       FLARE10 "${Y}" --loss_u_weight 0 --u_forward_min_weight 0.5
arm win0_lo0        FLARE10 "${Y}" --loss_u_weight 0 --loss_u_schedule window --u_schedule_hi 1.0 --u_schedule_bounds 0:0.5
arm soft_stack      FLARE10 "${Y}" --u_select_mode gaussian --u_select_sigma 0.1 --u_balance inverse_frequency --u_boundary_mode erode --u_boundary_radius 2 --u_keep_frac 0.5 --u_norm selected
arm linear_stack    FLARE10 "${Y}" --u_select_mode linear --u_select_sigma 0.2 --u_balance inverse_frequency_fg --u_boundary_mode boundary_only --u_boundary_radius 1
arm route_only      FLARE10 "${Y}" --u_class_mode only --u_class_names "Pancreas,Duodenum"
arm route_excl      FLARE10 "${Y}" --u_class_mode exclude --u_class_names "Liver,Spleen"
arm route_nonmas    FLARE10 "${Y}" --u_class_mode non_mastered
arm route_mastered  FLARE10 "${Y}" --u_class_mode mastered
arm teacher_student FLARE10 "${Y}" --u_teacher student
arm teacher_frozen  FLARE10 "${Y}" --u_teacher frozen --u_freeze_epoch 0
arm sham_perm       FLARE10 "${Y}" --u_targets permute_batch
arm sham_roll       FLARE10 "${Y}" --u_targets spatial_roll
arm view_weak       FLARE10 "${Y}" --u_student_view weak
arm normsel         FLARE10 "${Y}" --u_norm selected --loss_u_weight 0.1
arm tau099_lu2      FLARE10 "${Y}" --u_conf_thresh 0.99 --loss_u_weight 2.0
arm hidden_gt       FLARE10 "${Y}" --u_names_from train_l_hidden --u_gt_diagnostic
arm hidden_oracle   FLARE10 "${Y}" --u_names_from train_l_hidden --u_gt_diagnostic --u_targets gt
arm pool10          FLARE10 "${Y}" --u_pool_size 10
arm uonL_teacher    FLARE10 "${Y}" --u_names_from train_l
arm uonL_gt         FLARE10 "${Y}" --u_names_from train_l --u_gt_diagnostic --u_targets gt
arm syp_gt          SYP2 - --u_gt_diagnostic
arm syp_oracle      SYP2 - --u_gt_diagnostic --u_targets gt
arm syp_route       SYP2 - --u_gt_diagnostic --u_class_mode non_mastered --u_balance inverse_frequency_fg
echo "### done $(date '+%T'): arms=${n} failed=${fail}"
if [ "${SMOKE_KEEP:-0}" = 1 ]; then
    echo "throwaway root kept: ${CK}"
else
    rm -rf "${WORK}" && echo "throwaway root removed"
fi
exit $(( fail > 0 ))
