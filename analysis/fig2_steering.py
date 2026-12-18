"""Figure 2: steering dose-response on the neutral_system prompt (MMLU test split, 400 items, layer 20).

Delta CHECK log-odds vs alpha (paired against alpha = 0, item-bootstrap 95% CIs) for v_total,
v_persona and v_domain; each of the 5 norm-matched random directions (norm = ||v_total||) as a thin
grey line; the self_expert prompt effect on the same items as a dashed line with its CI band.

Source: results_steering/dose_response.csv, results_steering/summary.json.
Usage: python scripts/fig2_steering.py  (from the repo root) -> paper/figs/fig2_steering.{pdf,png}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from figstyle import AQUA, AX_BOTTOM, BLUE, FIG_H, FIG_W, GREY, GRID, ORANGE, apply_style, frac

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results_steering")
OUT = os.path.join(ROOT, "paper", "figs")


def main():
    apply_style()
    d = pd.read_csv(os.path.join(SRC, "dose_response.csv"))
    s = json.load(open(os.path.join(SRC, "summary.json")))
    pe, pe_lo, pe_hi = s["prompt_effect"]["logodds"]

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes(frac(0.42, AX_BOTTOM, FIG_W - 0.42 - 0.06, FIG_H - AX_BOTTOM - 0.06))
    ax.axhline(0, color="#191919", lw=0.6, zorder=1)
    ax.axvline(0, color="#191919", lw=0.6, zorder=1)
    ax.grid(color=GRID, lw=0.5, zorder=0)

    # random directions
    for i in range(5):
        r = d[d.direction == f"random{i}"].sort_values("alpha")
        ax.plot(r.alpha, r.d_logodds, color=GREY, lw=0.7, alpha=0.9, zorder=2,
                label="Random, same norm (×5)" if i == 0 else None)

    # prompt effect
    ax.axhspan(pe_lo, pe_hi, color="#191919", alpha=0.08, lw=0, zorder=1)
    ax.axhline(pe, color="#191919", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax.text(-2.2, pe + 0.07, "Expert prompt effect", fontsize=7, va="bottom", ha="left")

    styles = [("v_total", r"$v_{\mathrm{total}}$", BLUE, "o"),
              ("v_persona", r"$v_{\mathrm{persona}}$", ORANGE, "s"),
              ("v_domain", r"$v_{\mathrm{domain}}$", AQUA, "^")]
    for name, label, col, mk in styles:
        r = d[d.direction == name].sort_values("alpha")
        ax.errorbar(r.alpha, r.d_logodds,
                    yerr=[r.d_logodds - r.d_logodds_lo, r.d_logodds_hi - r.d_logodds],
                    color=col, lw=1.4, marker=mk, ms=3.5, mec="white", mew=0.5,
                    elinewidth=0.8, capsize=1.5, label=label, zorder=4)

    ax.set_xlabel(r"Steering coefficient $\alpha$ (added at layer 20)")
    ax.set_ylabel(r"$\Delta$ CHECK log-odds vs. $\alpha=0$")
    ax.set_xticks([-2, -1, -0.5, 0, 0.5, 1, 2])
    ax.set_xticklabels(["−2", "−1", "", "0", "", "1", "2"])
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-1.75, 1.95)
    ax.legend(loc="upper right", frameon=False, handlelength=1.6, borderaxespad=0.2,
              labelspacing=0.3, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig2_steering.{ext}"), dpi=300)
    print("prompt effect", pe, pe_lo, pe_hi)


if __name__ == "__main__":
    main()
