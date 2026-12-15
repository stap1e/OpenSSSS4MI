#!/usr/bin/env bash
# run_umech_v2.sh — Research Task V2: how unlabeled data improves learning
# through gradient dynamics (FLARE10, seed 2026, lambda_u = 1.0 throughout).
#
# THREE GPUs, no more: the default set is 0 1 2. A fourth GPU is refused, so
# the study cannot grow to six cards by accident, and GPUs 5 / 6 are refused
# outright (they carry the production chains, which must never be touched).
#
# The workers and every training run OUTSIDE tmux, each in its own session
# (setsid): closing a terminal or a tmux session cannot stop them, and
# stopping the workers never stops a training (a restarted worker finds the
# live process and waits for it).
#
#   bash semi/scripts/run_umech_v2.sh [GPU ...]          start / resume the study
#   bash semi/scripts/run_umech_v2.sh --status           plan, state of every arm, GPUs
#   bash semi/scripts/run_umech_v2.sh --stop             stop the workers (trainings go on)
#   bash semi/scripts/run_umech_v2.sh --smoke [GPU ...]  every arm for 12 iterations
#                                                     into a throwaway root
#
# Order (the registry): REF (reference run, resumed with the V2 diagnostics)
# -> G2..G6 -> U4-A..U4-D -> T1..T6. An arm that is interrupted is resumed
# from its own latest.pth (at most three attempts).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=python
OUT="$ROOT/results/u_gain_mechanisms_v2"
STATE="$OUT/v2_state"
SMOKE_ROOT=${TMPDIR:-/tmp}/umech_v2_smoke

case "${1:-}" in
  --status) cd "$ROOT" && "$PY" semi/experiments/umech_v2_dispatch.py --status; exit $? ;;
  --list)   cd "$ROOT" && "$PY" semi/experiments/umech_v2_dispatch.py --list | cut -c1-110; exit $? ;;
  --stop)
    n=0
    for p in $(pgrep -f "umech_v2_dispatch[.]py .*--worker"); do kill -TERM "$p" && n=$((n + 1)); done
    echo "stopped ${n} dispatcher worker(s); running trainings keep going"
    exit 0 ;;
esac

MODE=()
if [ "${1:-}" = "--smoke" ]; then MODE=(--smoke); shift; fi
[ $# -gt 0 ] || set -- 0 1 2
if [ $# -gt 3 ]; then
  echo "REFUSED: $# GPUs given; this study is a three-GPU run (default 0 1 2)." >&2
  exit 2
fi
if [ ${#MODE[@]} -eq 0 ] && [ ! -f "$OUT/MECHANISM_V2_EXPERIMENT_REGISTRY.yaml" ]; then
  echo "REFUSED: the registry is not written. Run: $PY semi/experiments/umech_v2_arms.py --write" >&2
  exit 2
fi

LOGS="$OUT/logs"; [ ${#MODE[@]} -gt 0 ] && LOGS="$SMOKE_ROOT/logs"
mkdir -p "$LOGS" "$STATE"
# This launcher is the only thing that grants training (dead-man's switch of
# the dispatcher). --smoke needs no grant and never touches the real root.
[ ${#MODE[@]} -eq 0 ] && export UMECH_V2_ALLOW_TRAIN=1
for g in "$@"; do
  case "${g}" in
    5|6) echo "REFUSED: GPU ${g} carries a running production chain." >&2; exit 2 ;;
  esac
  if pgrep -f "umech_v2_dispatch[.]py .*--worker ${g}\$" > /dev/null; then
    echo "GPU ${g}: worker already running, left alone"
    continue
  fi
  # the study must not land on a GPU somebody else is using (> 2 GB in use
  # and none of our own trainings on it)
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${g}" 2>/dev/null | head -n 1)
  ours=$(pgrep -f "train_u_mech[.]py .*--device cuda:${g}\$" | wc -l)
  if [ "${used:-0}" -gt 2000 ] && [ "${ours}" -eq 0 ]; then
    echo "REFUSED: GPU ${g} is in use by another job (${used} MiB) and is not one of ours." >&2
    exit 2
  fi
  setsid nohup "$PY" semi/experiments/umech_v2_dispatch.py ${MODE[@]+"${MODE[@]}"} --worker "${g}" \
    >> "$LOGS/worker_gpu${g}.stdout" 2>&1 < /dev/null &
  echo "GPU ${g}: dispatcher started (pid $!) -> $LOGS/worker_gpu${g}.log"
  sleep 2
done
