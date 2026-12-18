#!/usr/bin/env bash
# MedQA-USMLE, Qwen3-8B (Section 4.1, Tables 2 and 4). ~55 min on one A40.
set -euo pipefail
cd "$(dirname "$0")/../.."
python src/build_medqa.py                                           # data/medqa_questions.jsonl (600 items, seed 0)
python src/run_eval.py --task medqa --cost 0.5                      # all six MedQA conditions -> results_medqa/
python src/analysis.py
