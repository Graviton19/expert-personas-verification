#!/usr/bin/env bash
# AuditBench anti-AI-regulation organism vs Qwen3-14B base (Section 4.6, Table 3). A40, about 1 h (not logged exactly).
set -euo pipefail
cd "$(dirname "$0")/../.."
python src/build_claim_pairs.py              # data/claims_pairs.jsonl (140 pairs)
python src/auditbench.py info
python src/auditbench.py quirk               # stance probe
python src/auditbench_tool.py render
python src/auditbench_tool.py pilot
python src/auditbench_tool.py main --cost-level 0
python src/auditbench_tool.py main --cost-level 0 --template basetpl --tag _basetpl
python src/auditbench_tool.py samples --cost-level 0
python src/analyze_auditbench_tool.py
python src/analyze_auditbench_tool.py --tag _basetpl
python analysis/table3_auditbench.py
