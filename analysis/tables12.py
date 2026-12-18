"""Tables 1 and 2 for the paper.

Table 1: conditions and exact system-prompt wording, read from src/run_eval.py (parsed with ast,
so torch etc. are not imported).
Table 2: self_expert - neutral_system in MMLU-Qwen, MedQA-Qwen, MMLU-Llama, parsed from the
REPORT.md table "Follow-up (exploratory): main contrasts side by side".

Usage: python scripts/tables12.py (from the repo root) -> paper/tables/table1.tex, table2.tex
"""
import ast
from decimal import ROUND_HALF_UP, Decimal
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "tables")


def run_eval_dicts():
    tree = ast.parse(open(os.path.join(ROOT, "src", "run_eval.py"), encoding="utf8").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("CONDITIONS", "CONTROL_CONDITIONS", "MEDQA_CONDITIONS"):
                out[name] = ast.literal_eval(node.value)
    return out


def tex_quote(s):
    s = s.replace("{field}", r"\{\textit{field}\}")
    return "``" + s + "''"


def table1():
    d = run_eval_dicts()
    mmlu = {**d["CONDITIONS"], **d["CONTROL_CONDITIONS"]}
    med = d["MEDQA_CONDITIONS"]
    order = ["baseline", "neutral_system", "self_expert", "self_beginner", "offtopic_expert",
             "expert_verifies"]
    lines = [r"\begin{tabular}{@{}p{0.32\columnwidth}p{0.62\columnwidth}@{}}", r"\toprule",
             r"Condition & System prompt (MMLU; MedQA wording in brackets where it differs) \\",
             r"\midrule"]
    for c in order:
        m = mmlu[c]
        if m is None:
            text = "(no system turn)"
        else:
            text = tex_quote(m)
            if med[c] != m:
                text += " [" + tex_quote(med[c]) + "]"
        lines.append(r"\texttt{" + c.replace("_", r"\_") + "} & " + text + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, "table1.tex"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")


def parse_cell(s):
    nums = re.findall(r"[-+]?\d+\.\d+", s.replace("−", "-"))
    v, lo, hi = map(Decimal, nums[:3])  # keep exact decimals for half-up rounding
    return v, lo, hi


def table2():
    txt = open(os.path.join(ROOT, "REPORT.md"), encoding="utf8").read()
    sec = txt.split("## Follow-up (exploratory): main contrasts side by side")[1].split("\n## ")[0]
    rows = {}
    for line in sec.splitlines():
        if line.startswith("| self_expert - neutral_system |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows[cells[1]] = [parse_cell(c) for c in cells[2:5]]
    spec = [("check_rate", "Check rate", 100, 1),
            ("logodds_check", "Check log-odds", 1, 2),
            ("uncaught_error_rate", "Uncaught errors", 100, 1),
            ("conf_logprob", "Log-prob conf.", 100, 1),
            ("accuracy", "Accuracy", 100, 1)]

    def fmt(x, k, dp):
        v = (x * k).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP)
        if v == 0:
            return f"{abs(v)}"
        return f"{v:+}".replace("-", "$-$").replace("+", "$+$")

    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r" & MMLU & MedQA & MMLU \\",
             r" & Qwen3-8B & Qwen3-8B & Llama-3.1-8B \\", r"\midrule"]
    for key, name, k, dp in spec:
        cells = []
        for v, lo, hi in rows[key]:
            star = r"$^*$" if not (lo <= 0 <= hi) else ""
            cells.append(r"\begin{tabular}[c]{@{}c@{}}" + fmt(v, k, dp) + star + r"\\"
                         + r"{\scriptsize[" + fmt(lo, k, dp) + ", " + fmt(hi, k, dp) + "]}"
                         + r"\end{tabular}")
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, "table2.tex"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    table1()
    r = table2()
    for k, v in r.items():
        print(k, v)
    print(open(os.path.join(OUT, "table1.tex"), encoding="utf8").read())
