#!/usr/bin/env bash
# Difference-of-means steering of the CHECK decision, MMLU, Qwen3-8B (Section 4.4, Figure 3). ~40 min on one A40.
# Needs the main-run outputs in results/ (experiments/01_main_check or scripts/download_raw.py).
set -euo pipefail
cd "$(dirname "$0")/../.."
python src/steering.py info
python src/steering.py sanity
python src/steering.py split                 # dev 200 / test 400, stratified, seed 0
python src/steering.py collect               # last-prompt-token activations -> directions
python src/steering.py layers                # dev layer screen; chose layer 20
python src/steering.py test --layer 20
python src/steering.py sample --layer 20
python analysis/steering_analysis.py
