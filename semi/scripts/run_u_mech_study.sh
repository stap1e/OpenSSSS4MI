#!/bin/bash
# U-mech mechanism study: start the dispatcher workers (one per listed GPU) in
# their own tmux sessions. Idempotent: a GPU whose session is alive is left
# alone, so re-running after a reboot / interruption only adds the missing
# workers; a worker that has nothing left to do exits and its session closes.
#
#   bash semi/scripts/run_u_mech_study.sh [gpu ...]        default: 0 1 2
#   bash semi/scripts/run_u_mech_study.sh --status
#
# THREE GPUs, not six: this launch is the study's verification run, so the
# default set is 0 1 2 (was 0 1 2 3 4 7). Name the GPUs to use another set.
# At most three are accepted: a fourth is refused, so six workers cannot be
# started by accident. A worker takes the first runnable job in plan order, so
# with three workers the six donors run in two rounds and the rest of the plan
# follows (about 500 GPU-hours of core experiments: roughly 7 days on 3 cards).
#
# The worker itself is semi/experiments/u_mech_dispatch.py (its contract is in
# the file header). GPU 5 / 6 are refused: they carry the running U-gain
# production chains. No run is ever killed or overwritten; interrupted runs
# are continued with --resume by the worker that finds them. Nor is a worker:
# one that is already running on a GPU dropped from the set keeps going until
# its tmux session is stopped by hand.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY=python
LOG=results/u_gain_mechanisms/logs
mkdir -p "${LOG}"

if [ "${1:-}" = "--status" ]; then
    for g in 0 1 2; do
        if tmux has-session -t "umech_gpu${g}" 2>/dev/null; then
            printf 'gpu%s worker alive   %s\n' "${g}" "$(tail -n 1 "${LOG}/worker_gpu${g}.log" 2>/dev/null | cut -c1-150)"
        else
            printf 'gpu%s no worker      %s\n' "${g}" "$(tail -n 1 "${LOG}/worker_gpu${g}.log" 2>/dev/null | cut -c1-150)"
        fi
    done
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    exit 0
fi

[ $# -gt 0 ] || set -- 0 1 2
[ $# -le 3 ] || { echo "REFUSED: $# GPUs given; this study is a three-GPU verification run." >&2; exit 2; }
for g in "$@"; do
    case "${g}" in 5|6) echo "REFUSED: GPU ${g} carries a running production chain." >&2; exit 2 ;; esac
    s="umech_gpu${g}"
    if tmux has-session -t "${s}" 2>/dev/null; then
        echo "${s}: already running"
        continue
    fi
    tmux new-session -d -s "${s}" \
        "cd '$(pwd)' && UMECH_ALLOW_TRAIN=1 ${PY} semi/experiments/u_mech_dispatch.py --worker ${g} >> ${LOG}/worker_gpu${g}.stdout 2>&1; echo \"[\$(date '+%F %T')] worker gpu${g} exited\" >> ${LOG}/worker_gpu${g}.stdout"
    echo "${s}: started"
done
