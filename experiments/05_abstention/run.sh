#!/usr/bin/env bash
# "I don't know" abstention variant, MMLU, Qwen3-8B (Section 4.2, Robustness). ~15 min on one A40.
set -euo pipefail
cd "$(dirname "$0")/../.."
python src/run_eval.py --cost 0.5 --conds neutral_system,self_expert,self_beginner,offtopic_expert --only abstain
python src/analysis.py
