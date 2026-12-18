#!/usr/bin/env bash
# Follow-up personas and identities on MMLU, Qwen3-8B (Section 4.3, Figure 2). ~1 h on one A40.
set -euo pipefail
cd "$(dirname "$0")/../.."
python src/run_eval.py --cost 0.5 --optional --conds id_qwen,id_claude,id_gpt4,id_small   # AI identities
python src/run_eval.py --cost 0.5 --conds ai_expert,human_plain                         # AI-framed expert, plain human
python src/run_eval.py --cost 0.5 --conds mismatch_expert                               # expert in another science
python src/run_eval.py --cost 0.5 --conds grade_student,grade_professor,grade_nobel     # expertise ladder
python src/analysis.py
