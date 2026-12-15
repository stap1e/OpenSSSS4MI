#!/bin/bash
# run_sgdyna_queue.sh — Research Task SGDyna: the scheduler of the reorganized queue.
#
# It re-reads the experiment registry (results/structured_gradient_dynamics/
# SGDYNA_EXPERIMENT_REGISTRY.yaml) before EVERY claim, so the effective task
# list is what is on disk now: P0 first (finish the running arms, D0-D3, the
# offline gradient diagnostics), then P1 (pool200, uonL_teacher, the eligible
# hidden-GT arms, then the eight arms the research lead restored on 2026-12-10
# 15:35 - routing: route_nobig, balance, balance_fg, core_erode1, band_only1;
# data pool: pool10, pool50, uonL_gt - and the function-space / curvature /
# data-pool analyses), P2 never automatically. Paused arms (53 U-gain) are not
# claimed by anyone: not here, not by a chain launcher, not by the trainers.
# The static decisions live in semi/experiments/sgdyna/registry.py; the YAML
# is re-written from it with `python semi/experiments/sgdyna/registry.py --write`.
#
#   bash scripts/run_sgdyna_queue.sh            start (detached, inside its own session)
#   bash scripts/run_sgdyna_queue.sh status     what is runnable / running / done
#   bash scripts/run_sgdyna_queue.sh list       the launch order
#   bash scripts/run_sgdyna_queue.sh dry        one scheduler round, nothing launched
#
# GPUs: only 0 / 1 / 2 / 5 / 6 (3 / 4 / 7 belong to other users); a training
# gets a GPU only when it is free, an offline diagnostic only memory to spare.
# Nothing is ever killed: trainings run in their own session, and stopping the
# scheduler (SGDYNA_QUEUE_PID) does not stop them.
set -uo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
PY=python
MODE="${1:-start}"
STATE="${PROJECT_ROOT}/results/structured_gradient_dynamics/queue_state"
case "${MODE}" in
    status|list) "${PY}" semi/experiments/sgdyna_queue.py "--${MODE}" ;;
    dry)        "${PY}" semi/experiments/sgdyna_queue.py --dry ;;
    start)
        "${PY}" semi/experiments/sgdyna/registry.py --write || echo "[sgdyna] registry refresh failed (non-fatal)"
        mkdir -p "${STATE}" "${PROJECT_ROOT}/results/structured_gradient_dynamics/logs"
        if [ -f "${STATE}/queue.pid" ] && kill -0 "$(cat "${STATE}/queue.pid")" 2>/dev/null; then
            echo "[sgdyna] a scheduler is already alive (pid $(cat "${STATE}/queue.pid")); nothing started."
            exit 0
        fi
        # dead-man's switch: a bare scheduler never launches full training
        export SGDYNA_ALLOW_TRAIN="${SGDYNA_ALLOW_TRAIN:-1}"
        setsid nohup "${PY}" semi/experiments/sgdyna_queue.py \
            >> "${PROJECT_ROOT}/results/structured_gradient_dynamics/logs/queue_stdout.log" 2>&1 < /dev/null &
        PID=$!
        echo "${PID}" > "${STATE}/queue.pid"
        sleep 3
        if kill -0 "${PID}" 2>/dev/null; then
            echo "[sgdyna] scheduler started (pid ${PID}), $(date '+%F %T'); log results/structured_gradient_dynamics/logs/queue.log"
        else
            echo "[sgdyna] scheduler exited at once; see logs/queue_stdout.log" >&2
            exit 1
        fi ;;
    *) echo "usage: run_sgdyna_queue.sh [start|status|list|dry]" >&2; exit 2 ;;
esac
