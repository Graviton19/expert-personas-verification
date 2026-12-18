#!/usr/bin/env bash
# Llama-3.1-8B-Instruct on the same MMLU items (Section 4.1, Tables 2 and 4). ~30 min on one A40.
# Requires access to the gated meta-llama repo (set HF_TOKEN).
set -euo pipefail
cd "$(dirname "$0")/../.."
python src/run_eval.py --model meta-llama/Llama-3.1-8B-Instruct --cost 0.5 \
  --conds baseline,neutral_system,self_expert,self_beginner,offtopic_expert,expert_verifies --only logprob,verbal,check
python src/analysis.py
