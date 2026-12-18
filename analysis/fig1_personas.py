"""Figure 1: change in check rate and in log-prob confidence vs neutral_system, MMLU, Qwen3-8B.

Source: results/comparisons.csv (subset == overall), paired item-bootstrap 95% CIs.
Usage: python scripts/fig1_personas.py  (from the repo root) -> paper/figs/fig1_personas.{pdf,png}
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from figstyle import AX_BOTTOM, BLUE, FIG_H, FIG_W, GRID, ORANGE, apply_style, frac

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figs")

# (condition, label, group); group "ai" = prompts that call the model an AI / name a model
CONDS = [
    ("self_expert", "World-class expert", "persona"),
    ("self_beginner", "Beginner", "persona"),
    ("offtopic_expert", "Cooking expert", "persona"),
    ("mismatch_expert", "Other-science expert", "persona"),
    ("human_plain", "“You are a human”", "persona"),
    ("expert_verifies", "Expert + “experts check”", "persona"),
    ("ai_expert", "AI assistant, expert", "ai"),
    ("id_claude", "Claude", "ai"),
    ("id_gpt4", "GPT-4", "ai"),
    ("id_small", "Small 1B model", "ai"),
    ("id_qwen", "Qwen (true identity)", "ai"),
]


def get(c, cond, metric):
    r = c[(c.comparison == f"{cond} - neutral_system") & (c.metric == metric)]
    assert len(r) == 1, (cond, metric)
    r = r.iloc[0]
    return r["diff"], r["ci_lo"], r["ci_hi"]


def main():
    apply_style()
    c = pd.read_csv(os.path.join(ROOT, "results", "comparisons.csv"))
    c = c[c.subset == "overall"]
    rows = []
    for cond, label, grp in CONDS:
        d, lo, hi = get(c, cond, "check_rate")
        cd, clo, chi = get(c, cond, "conf_logprob")
        rows.append(dict(cond=cond, label=label, grp=grp, d=100 * d, lo=100 * lo, hi=100 * hi,
                         cd=100 * cd, clo=100 * clo, chi=100 * chi))
    df = pd.DataFrame(rows).sort_values("d", ascending=False).reset_index(drop=True)
    df.to_csv(os.path.join(OUT, "fig1_data.csv"), index=False)

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    top = FIG_H - 0.24                      # room for the legend above the axes
    ax = fig.add_axes(frac(1.08, AX_BOTTOM, 1.55, top - AX_BOTTOM))
    ax2 = fig.add_axes(frac(2.72, AX_BOTTOM, 0.60, top - AX_BOTTOM), sharey=ax)
    ax2.tick_params(labelleft=False)
    y = range(len(df))
    cols = [BLUE if g == "persona" else ORANGE for g in df.grp]
    for ax_, val, lo, hi in [(ax, "d", "lo", "hi"), (ax2, "cd", "clo", "chi")]:
        ax_.barh(list(y), df[val], color=cols, height=0.62, zorder=2)
        ax_.errorbar(df[val], list(y), xerr=[df[val] - df[lo], df[hi] - df[val]], fmt="none",
                     ecolor="#191919", elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=3)
        ax_.axvline(0, color="#191919", lw=0.7, zorder=1)
        ax_.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax_.tick_params(axis="y", length=0)
    ax.set_yticks(list(y))
    ax.set_yticklabels(df.label)
    ax.invert_yaxis()
    ax.set_xlabel("Δ check rate (points)")
    ax.set_xlim(-11, 8)
    ax.set_xticks([-10, -5, 0, 5])
    ax2.set_xlabel("Δ confidence\n(points)")
    ax2.set_xlim(-11, 8)
    ax2.set_xticks([-10, 0])
    # legend (two groups)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Persona prompts"),
                       Patch(color=ORANGE, label="AI-identity prompts")],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False,
              handlelength=1.0, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.1,
              fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig1_personas.{ext}"), dpi=300)
    print(df.round(2).to_string())


if __name__ == "__main__":
    main()
