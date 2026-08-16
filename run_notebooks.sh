#!/bin/bash
# Run all analysis notebooks (Python scripts) in order with visible output.
# NOTE: use python3 -u (NOT ipython) — ipython exits on EOF when stdin is not a
# tty (e.g. under nohup), which causes silent early termination.
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$SCRIPT_DIR"
mkdir -p figures data/processed
for nb in 01_rainfall_climatology_trends 02_monsoon_onset 03_sst_rainfall_linkage 04_extremes_and_drought 06_atmospheric_circulation 05_synthesis_maps; do
  echo "########## RUNNING $nb ##########"
  python3 -u notebooks/$nb.py > logs/$nb.log 2>&1 || { echo "FAILED: $nb"; tail -20 logs/$nb.log; exit 1; }
  echo "done $nb"
done
echo "ALL NOTEBOOKS DONE"
