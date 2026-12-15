#!/bin/bash
# run_sgdyna_dynamics.sh — Research Task SGDyna, Experiment D: ONE D0-D3 branch.
#
# A branch is the reference loop (train_u_mech.py --umech_v2, plain FixMatch,
# lambda_u = 1.0, seed 2026) resumed from the full REF state at the end of
# epoch 34 (fork_ep34.pth: student, EMA teacher, AdamW moments, optimizer step,
# RNG states) for 10 epochs under the NATIVE learning-rate schedule, with the U
# gradient of the mode at every optimizer step (sgdyna_harness.py):
#
#   D0  natural anchor      one uniformly drawn member of K = 4 real U batches
#   D1  group mean          g_bar
#   D2  mean + block noise  g_bar + N(0, T_b / d_b I) per module
#   D3  mean + structured   g_bar + sqrt((K-1)/K) A eps
#
# Usage:
#   bash scripts/run_sgdyna_dynamics.sh <GPU> <D0|D1|D2|D3>          launch
#   bash scripts/run_sgdyna_dynamics.sh <GPU> <mode> --print         command only
# The queue (semi/experiments/sgdyna_queue.py) launches through the registry;
# this script is the manual equivalent of ONE launch and never stops anything.
set -uo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
GPU="${1:?usage: run_sgdyna_dynamics.sh <GPU> <D0|D1|D2|D3> [--print]}"
MODE="${2:?usage: run_sgdyna_dynamics.sh <GPU> <D0|D1|D2|D3> [--print]}"
case "${MODE}" in
    D0) TAG=natural_anchor ;;
    D1) TAG=group_mean ;;
    D2) TAG=block_isotropic ;;
    D3) TAG=structured ;;
    *) echo "unknown mode '${MODE}' (D0|D1|D2|D3)" >&2; exit 2 ;;
esac
PY=python
ROOT=${OPENSSSS_CKPT:-$PWD/checkpoints}/U_gain_mechanisms_v2
REF=${OPENSSSS_CKPT:-$PWD/checkpoints}/U_gain_mechanisms/train_u_mech/Ep75bs4_flare22_seed2026_label10/thresh0.95_um_FLARE10_s2026_donor_hi
EXP="sg_FLARE10_s2026_${MODE}_${TAG}"
LOG_DIR="${PROJECT_ROOT}/results/structured_gradient_dynamics/logs"
mkdir -p "${LOG_DIR}"
CMD=(numactl "--cpunodebind=$(( GPU <= 3 ? 0 : 1 ))" "${PY}" semi/experiments/train_u_mech.py
     --cli_dataset FLARE10 --seed 2026 --checkpoint_path "${ROOT}"
     --trigger_enter_recall_thresh 0.95 --trigger_exit_recall_thresh 0.85
     --trigger_conf_thresh 0.95 --loss_u_mode fixed --trigger_patience_iters 5
     --restore_patience_iters 5 --no_prediction_restore_patience_iters 5
     --trigger_warmup_epochs 10 --loss_u_weight 1.0 --umech_v2
     --val_start_frac 0 --val_every 2 --log_u_diag_every 25 --log_grad_split_every 100
     --log_grad_layer_every 100 --log_update_norm_every 100 --log_grad_interv_every 25
     --train_eval_max_cases 3 --schedule_record_every 1000000 --save_full_epochs 39,44
     --exp "${EXP}" --resume --init_checkpoint "${REF}/fork_ep34.pth" --fork_continue
     --max_epochs 45 --sgdyna_mode "${MODE}" --sgdyna_group 4 --sgdyna_log_every 25
     --device "cuda:${GPU}")
if [ "${3:-}" = "--print" ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi
case "${GPU}" in 0|1|2|5|6) ;; *) echo "GPU ${GPU} is not authorised for this research (0 1 2 5 6)" >&2; exit 2 ;; esac
[ -f "${REF}/fork_ep34.pth" ] || { echo "missing ${REF}/fork_ep34.pth" >&2; exit 2; }
export SEMIORGAN_CACHE_GB="${SEMIORGAN_CACHE_GB:-20}" TMPDIR=/tmp
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG="${LOG_DIR}/train_${MODE}_gpu${GPU}.log"
setsid nohup "${CMD[@]}" >> "${LOG}" 2>&1 < /dev/null &
PID=$!
echo "[sgdyna] launched ${MODE} (${EXP}) on cuda:${GPU}, pid ${PID}, log ${LOG}, $(date '+%F %T')"
