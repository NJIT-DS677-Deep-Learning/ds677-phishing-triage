#!/bin/bash
# Run locally or on an allocated compute node after the clean evaluation.
set -euo pipefail
cd "$(dirname "$0")"
python src/perturb.py --kind none --strength 0 --seed 0
for s in 0.5 1; do
  for k in synonym obfuscate dropkw; do
    python src/perturb.py --kind "$k" --strength "$s" --seed 0
  done
done
python src/make_figures.py
