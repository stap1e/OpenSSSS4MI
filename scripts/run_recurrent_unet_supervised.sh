#!/usr/bin/env bash
# Full-label experiments. Preview by default. Same CLI for both datasets.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset="${1:-AMOS240}"
if (( $# )); then shift; fi
case "$dataset" in
  AMOS240) iterations=60 ;;
  FLARE20) iterations=50 ;;
  *) echo "choose AMOS240 or FLARE20" >&2; exit 2 ;;
esac
for arg in "$@"; do
  case "$arg" in
    --mode*|--cli_dataset*|--config*|--base_dir*|--labelnum*|--teacher-steps*|--num*)
      echo "This preset fixes the dataset and uses the complete labeled train split." >&2
      exit 2 ;;
  esac
done
exec bash scripts/run_loop_unet.sh --arms R0,R1,R2,R3,R4,R4U,R13 \
    --tag direct_v1 --lr 0.001 --iterations "$iterations" --checkpointing \
    "$@" --cli_dataset "$dataset" --mode supervised
