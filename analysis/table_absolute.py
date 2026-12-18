"""Table tab:absolute (absolute values per condition) from the per-setting metrics.csv summary files.

Usage: python analysis/table_absolute.py   -> paper/tables/table_absolute.tex
"""
import os

import pandas as pd

ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "paper", "tables", "table_absolute.tex")
SETTINGS = [("results", "MMLU", "Qwen"), ("results_medqa", "MedQA", "Qwen"), ("results_llama", "MMLU", "Llama")]
CONDS = [("neutral_system", "neutral"), ("self_expert", "expert")]
METRICS = ["accuracy", "conf_logprob", "check_rate", "uncaught_error_rate", "score", "auroc_logprob", "ece_logprob"]


def main():
    lines = ["% Absolute values per condition. Source: results/metrics.csv, results_medqa/metrics.csv,",
             "% results_llama/metrics.csv (subset=overall), matching REPORT.md per-condition tables.",
             r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
             r"Setting & Cond. & Acc. & Conf. & Check & Unc. & Score & AUROC & ECE \\"]
    for d, data, model in SETTINGS:
        m = pd.read_csv(os.path.join(ROOT, d, "metrics.csv"))
        m = m[m.subset == "overall"].set_index(["condition", "metric"])["value"]
        lines.append(r"\midrule")
        for (cond, label), first in zip(CONDS, (data, model)):
            vals = " & ".join(f"{m[(cond, k)]:.3f}" for k in METRICS)
            lines.append(f"{first:<5} & {label:<7} & {vals} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(OUT, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print(open(OUT, encoding="utf8").read())


if __name__ == "__main__":
    main()
