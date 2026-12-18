#!/usr/bin/env bash
# Main CHECK task on MMLU, Qwen3-8B (Section 4.1-4.2, Tables 2 and 4, Figure 1). ~40 min on one A40.
# Writes per-sample JSONL to results/ (raw outputs are on the HF dataset, not in this repo).
set -euo pipefail
cd "$(dirname "$0")/../.."
python src/build_mmlu.py                                            # data/questions.jsonl (600 items, seed 0)
python src/run_eval.py --show-template                              # prints the rendered prompts and token ids
python src/run_eval.py --cost 0.5                                   # baseline, self_expert, self_beginner, expert_verifies
python src/run_eval.py --cost 0.5 --conds neutral_system,offtopic_expert
python src/analysis.py                                              # metrics.csv, comparisons.csv, REPORT.md sections
