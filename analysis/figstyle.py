"""Shared matplotlib style for the paper figures: vector PDF, Times-like serif, >= 7 pt.

Colors are the first three slots of the validated categorical palette from the dataviz
skill (blue, orange, aqua), plus greys for context marks.
"""
import matplotlib as mpl

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
GREY = "#9c9c9c"
GRID = "#e6e6e6"
TEXT2 = "#666666"


def apply_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.pad_inches": 0.02,
    })


# Shared canvas for the two column figures (Figures 2 and 3): exactly \columnwidth wide, so LaTeX
# does not rescale them, with the same height and the same bottom margin, so that their x-axes sit
# at the same height when the two figures are placed side by side at the top of a page.
FIG_W, FIG_H = 3.375, 2.7      # inches
AX_BOTTOM = 0.46               # inches from the bottom edge to the x-axis


def frac(left_in, bottom_in, width_in, height_in):
    """Axes rectangle in figure fractions from inches on the shared canvas."""
    return [left_in / FIG_W, bottom_in / FIG_H, width_in / FIG_W, height_in / FIG_H]
