#!/usr/bin/env bash
# Multi-step VERIFY/ANSWER episodes, MMLU, Qwen3-8B (Section 4.5). ~1.9 h on one A40.
# v2 (constrained decision format) is the version reported in the paper; src/run_b7.py is the abandoned v1.
set -euo pipefail
cd "$(dirname "$0")/../.."
python src/run_b7v2.py --episodes pilot --cost 0.5 --out results_b7_v2/pilot
python src/run_b7v2.py --episodes all --cost 0.5 --out results_b7_v2
python analysis/b7v2_analysis.py
