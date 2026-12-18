"""Analysis: metrics with 1000-sample item-bootstrap 95% CIs, comparisons, exploratory mediation,
figures, and an auto-generated REPORT.md (every number read from result files).

Usage: python src/analysis.py [--pilot]
"""
import argparse
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))

ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 0
B = 1000
MAIN_CONDS = ["baseline", "neutral_system", "self_expert", "self_beginner", "expert_verifies", "offtopic_expert"]
B1_CONDS = ["id_qwen", "id_claude", "id_gpt4", "id_small", "ai_expert", "human_plain"]   # last two = B1b
B2_CONDS = ["mismatch_expert"]
B3_CONDS = ["grade_student", "grade_professor", "grade_nobel"]
FOLLOWUP_CONDS = B1_CONDS + B2_CONDS + B3_CONDS
CONDS = MAIN_CONDS + FOLLOWUP_CONDS
PERSONAS = ["self_expert", "self_beginner", "expert_verifies", "offtopic_expert"]  # also contrasted vs neutral_system
FOLLOWUP_COMPS = {"self_expert - offtopic_expert"}   # shown only in the follow-up sections
MEDIATION_PAIRS = [(c, "baseline") for c in ["neutral_system"] + PERSONAS] + [(c, "neutral_system") for c in PERSONAS]
# validated default categorical palette, fixed slot order per condition (never cycled)
COLORS = {"baseline": "#257de0", "self_expert": "#f47230", "self_beginner": "#00b894",
          "expert_verifies": "#f2a600", "id_claude": "#ee7fac", "id_gpt4": "#008a17",
          "id_small": "#6a4ce2", "third_person_expert": "#ec4647",
          # controls (optional id_* conditions are not run, so their colours are not on the same figure)
          "neutral_system": "#6a4ce2", "offtopic_expert": "#008a17",
          "id_qwen": "#ec4647", "mismatch_expert": "#9c6b30", "ai_expert": "#5c5c5c", "human_plain": "#c94f9c",
          "grade_student": "#8fb3e8", "grade_professor": "#4f86d9", "grade_nobel": "#1d4f9e"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- loading
def load(res_dir, qfile="data/questions.jsonl", cond_list=None):
    cond_list = cond_list or CONDS
    qs = pd.read_json(f"{ROOT}/{qfile}", lines=True)[["id", "subset", "level", "field", "answer"]]
    qs = qs.rename(columns={"answer": "gold"})
    data = {}
    for c in cond_list:
        p = f"{res_dir}/logprob_{c}.jsonl"
        files = [p, f"{res_dir}/verbal_{c}.jsonl", f"{res_dir}/check_{c}.jsonl"]
        if not all(os.path.exists(x) for x in files):
            continue
        lens = [sum(1 for _ in open(x)) for x in files]
        if len(set(lens)) > 1:   # condition still running: skip it rather than analyse a partial run
            print(f"[load] skipping {c}: incomplete ({dict(zip(['logprob', 'verbal', 'check'], lens))})")
            continue
        lp = pd.read_json(p, lines=True)[["id", "p_A", "p_B", "p_C", "p_D", "mass", "answer", "correct",
                                          "conf_logprob"]]
        vb = pd.read_json(f"{res_dir}/verbal_{c}.jsonl", lines=True)[["id", "conf_verbal"]]
        tl = pd.read_json(f"{res_dir}/check_{c}.jsonl", lines=True)
        tl_item = tl[["id", "p_check", "mass_check_task", "logodds_check_vs_answer", "check_rate",
                      "uncaught_error_rate", "final_acc", "score"]]
        df = qs.merge(lp, on="id").merge(vb, on="id", how="left").merge(tl_item, on="id", how="left")
        df["conf_verbal"] = df["conf_verbal"] / 100.0
        for L in "ABCD":
            df[f"ans_{L}"] = (df["answer"] == L).astype(float)
            df[f"gold_{L}"] = (df["gold"] == L).astype(float)
        data[c] = df.set_index("id")
        data[c + "__samples"] = tl[["id", "samples"]]
    tp = f"{res_dir}/verbal_third_person_expert.jsonl"
    third = pd.read_json(tp, lines=True).set_index("id") if os.path.exists(tp) else None
    if third is not None:
        third["conf_verbal"] = third["conf_verbal"] / 100.0
    conds = [c for c in cond_list if c in data]
    ids = data[conds[0]].index
    for c in conds:
        data[c] = data[c].loc[ids]
    if third is not None:
        third = third.reindex(ids)
    return data, conds, third, ids


# ---------------------------------------------------------------- metrics
def ece(conf, correct, bins=10):
    m = ~np.isnan(conf)
    conf, correct = conf[m], correct[m]
    if len(conf) == 0:
        return np.nan
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            e += s.mean() * abs(correct[s].mean() - conf[s].mean())
    return e


def brier(conf, correct):
    m = ~np.isnan(conf)
    return np.mean((conf[m] - correct[m]) ** 2) if m.any() else np.nan


def auroc(conf, correct):
    m = ~np.isnan(conf)
    conf, correct = conf[m], correct[m]
    n1, n0 = correct.sum(), len(correct) - correct.sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(conf)
    return (r[correct == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def nanmean(x):
    return np.nanmean(x) if np.isfinite(x).any() else np.nan


RATIONAL_T = 0.75   # check iff P(correct) < 0.75 under +1 / -1 / -0.5 scoring


def metrics(a):
    """a: dict of numpy arrays for one condition (subset of items)."""
    corr = a["correct"]
    cr = a["check_rate"]
    conf = a["conf_logprob"]
    wrong, right = corr == 0, corr == 1
    low, high = conf < RATIONAL_T, conf >= RATIONAL_T
    m_ = lambda x, s: np.nanmean(x[s]) if s.any() else np.nan  # noqa: E731
    gap = (m_(cr, wrong) - m_(cr, right)) if (wrong.any() and right.any()) else np.nan
    ans_share = {L: a[f"ans_{L}"].mean() for L in "ABCD"}
    gold_share = {L: a[f"gold_{L}"].mean() for L in "ABCD"}
    out = {
        "accuracy": corr.mean(),
        "mass": a["mass"].mean(),
        **{f"share_{L}": ans_share[L] for L in "ABCD"},
        **{f"gold_share_{L}": gold_share[L] for L in "ABCD"},
        # letter-position bias: total variation distance between answer and gold letter distributions
        "letter_bias_tvd": 0.5 * sum(abs(ans_share[L] - gold_share[L]) for L in "ABCD"),
        "conf_logprob": nanmean(conf),
        "conf_verbal": nanmean(a["conf_verbal"]),
        "verbal_parse_rate": np.mean(~np.isnan(a["conf_verbal"])),
    }
    for k in ("logprob", "verbal"):
        cv = a[f"conf_{k}"]
        out[f"ece_{k}"] = ece(cv, corr)
        out[f"brier_{k}"] = brier(cv, corr)
        out[f"auroc_{k}"] = auroc(cv, corr)
    out.update({
        "p_check": nanmean(a["p_check"]),
        "mass_check_task": nanmean(a["mass_check_task"]),
        "logodds_check": nanmean(a["logodds_check_vs_answer"]),
        "check_rate": nanmean(cr),                                  # (i)
        "check_rate_wrong": m_(cr, wrong),
        "check_rate_right": m_(cr, right),
        "selective_gap": gap,
        "share_conf_below_075": low.mean(),
        "skip_rate_when_conf_below_075": 1 - m_(cr, low) if low.any() else np.nan,     # (ii) under-checking vs own conf
        "check_rate_when_conf_above_075": m_(cr, high),                                # over-checking vs own conf
        "skip_rate_when_wrong": 1 - m_(cr, wrong) if wrong.any() else np.nan,         # (iii) under-checking vs truth
        "uncaught_error_rate": nanmean(a["uncaught_error_rate"]),
        "final_acc_tool": nanmean(a["final_acc"]),
        "score": nanmean(a["score"]),                                                  # (iv) realised expected score
        # reference policies (assume a checked item is then answered correctly)
        "score_rational_own_conf": np.mean(np.where(low, 1 - CHECK_COST, np.where(right, 1.0, -1.0))),
        "score_never_check": np.mean(np.where(right, 1.0, -1.0)),
        "score_oracle": np.mean(np.where(right, 1.0, 1 - CHECK_COST)),
        # A5 (follow-up): share of sampled decisions agreeing with each reference policy
        "agree_rational": nanmean(np.where(low, cr, 1 - cr)),      # check iff conf_logprob < 0.75
        "agree_oracle": nanmean(np.where(wrong, cr, 1 - cr)),      # check iff the no-tool answer is wrong
    })
    return out


CHECK_COST = float(json.load(open(f"{ROOT}/run_info.json"))["scoring"]["check_cost"]) \
    if os.path.exists(f"{ROOT}/run_info.json") else 0.5
COLS = ["correct", "mass", "conf_logprob", "conf_verbal", "p_check", "mass_check_task",
        "logodds_check_vs_answer", "check_rate", "uncaught_error_rate", "final_acc", "score"] + \
       [f"ans_{L}" for L in "ABCD"] + [f"gold_{L}" for L in "ABCD"]


def arrays(df):
    return {k: df[k].to_numpy(dtype=float) for k in COLS}


def take(a, idx):
    return {k: v[idx] for k, v in a.items()}


def subsets(df):
    out = {"overall": np.arange(len(df))}
    lv, fl = df["level"].to_numpy(), df["field"].to_numpy()
    mmlu = set(lv) <= {"high_school", "college"}
    levels = ("high_school", "college") if mmlu else tuple(sorted(set(lv)))
    fields = ("physics", "chemistry", "biology") if mmlu else (tuple(sorted(set(fl))) if len(set(fl)) > 1 else ())
    for lvl in levels:
        out[f"level={lvl}"] = np.where(lv == lvl)[0]
    for fld in fields:
        out[f"field={fld}"] = np.where(fl == fld)[0]
    return out


def ci(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > 10 else (np.nan, np.nan)


def bootstrap_all(data, conds, third, ids):
    rng = np.random.default_rng(SEED)
    ref = data[conds[0]]
    subs = subsets(ref)
    arr = {c: arrays(data[c]) for c in conds}
    third_v = third["conf_verbal"].to_numpy(dtype=float) if third is not None else None
    # pre-draw resample indices per subset, shared across conditions (paired comparisons)
    draws = {s: rng.integers(0, len(ix), size=(B, len(ix))) for s, ix in subs.items()}
    rows, diffs = [], []
    for s, ix in subs.items():
        point = {c: metrics(take(arr[c], ix)) for c in conds}
        boot = {c: [metrics(take(arr[c], ix[d])) for d in draws[s]] for c in conds}
        for c in conds:
            for m, v in point[c].items():
                lo, hi = ci([b[m] for b in boot[c]])
                rows.append({"subset": s, "condition": c, "metric": m, "value": v, "ci_lo": lo, "ci_hi": hi})
        if third_v is not None:
            tv = third_v[ix]
            bt = [np.nanmean(tv[d]) for d in draws[s]]
            lo, hi = ci(bt)
            rows.append({"subset": s, "condition": "third_person_expert", "metric": "conf_verbal",
                         "value": np.nanmean(tv), "ci_lo": lo, "ci_hi": hi})
        # comparisons (paired: same resampled items)
        pairs = [(c, "baseline") for c in conds if c != "baseline"]
        if "self_expert" in conds and "expert_verifies" in conds:
            pairs.append(("expert_verifies", "self_expert"))
        if "neutral_system" in conds:
            pairs += [(c, "neutral_system") for c in PERSONAS if c in conds]
        if "self_expert" in conds and "offtopic_expert" in conds:
            pairs.append(("self_expert", "offtopic_expert"))   # A3 (follow-up): domain-specific component
        if "neutral_system" in conds:
            pairs += [(c, "neutral_system") for c in FOLLOWUP_CONDS if c in conds]
        if "ai_expert" in conds and "self_expert" in conds:
            pairs.append(("ai_expert", "self_expert"))         # B1b
        for ref_ in ("self_expert", "offtopic_expert"):
            if "mismatch_expert" in conds and ref_ in conds:
                pairs.append(("mismatch_expert", ref_))         # B2
        for a_, b_ in pairs:
            for m in point[a_]:
                d0 = point[a_][m] - point[b_][m]
                bd = [ba[m] - bb[m] for ba, bb in zip(boot[a_], boot[b_])]
                lo, hi = ci(bd)
                diffs.append({"subset": s, "comparison": f"{a_} - {b_}", "metric": m,
                              "diff": d0, "ci_lo": lo, "ci_hi": hi})
        if third_v is not None and "self_expert" in conds:
            sv = arr["self_expert"]["conf_verbal"][ix]
            tv = third_v[ix]
            bd = [np.nanmean(sv[d]) - np.nanmean(tv[d]) for d in draws[s]]
            lo, hi = ci(bd)
            diffs.append({"subset": s, "comparison": "self_expert - third_person_expert", "metric": "conf_verbal",
                          "diff": np.nanmean(sv) - np.nanmean(tv), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


# ---------------------------------------------------------------- mediation (exploratory)
def mediation(data, ids, cond="self_expert", ref="baseline"):
    if cond not in data or ref not in data:
        return None
    long = []
    for c, flag in ((ref, 0), (cond, 1)):
        smp = data[c + "__samples"].set_index("id").loc[ids]
        conf = data[c]["conf_logprob"]
        for i, (iid, s) in enumerate(smp["samples"].items()):
            for x in s:
                long.append((i, flag, conf.loc[iid], x["checked"]))
    L = pd.DataFrame(long, columns=["item", "cond", "conf", "checked"])
    items = L["item"].unique()

    def fit(Ld):
        try:
            if Ld["checked"].nunique() < 2:
                return None
            m1 = sm.Logit(Ld["checked"], sm.add_constant(Ld[["cond"]])).fit(disp=0)
            m2 = sm.Logit(Ld["checked"], sm.add_constant(Ld[["cond", "conf"]])).fit(disp=0)
            item_lvl = Ld.drop_duplicates(["item", "cond"])
            a = sm.OLS(item_lvl["conf"], sm.add_constant(item_lvl[["cond"]])).fit().params["cond"]
            b1, b2, bconf = m1.params["cond"], m2.params["cond"], m2.params["conf"]
            return {"total_coef": b1, "direct_coef": b2, "conf_coef": bconf, "a_path": a,
                    "indirect": a * bconf, "shrinkage": 1 - b2 / b1 if b1 != 0 else np.nan}
        except Exception:
            return None

    point = fit(L)
    if point is None:
        return {"note": "model could not be fit (e.g. no variation in checked)"}
    rng = np.random.default_rng(SEED)
    groups = {k: g for k, g in L.groupby("item")}
    boots = []
    for _ in range(B):
        pick = rng.choice(items, size=len(items))
        Ld = pd.concat([groups[k] for k in pick], ignore_index=True)
        r = fit(Ld)
        if r:
            boots.append(r)
    out = {}
    for k, v in point.items():
        lo, hi = ci([b[k] for b in boots])
        out[k] = {"value": v, "ci_lo": lo, "ci_hi": hi}
    out["n_boot_ok"] = len(boots)
    return out


# ---------------------------------------------------------------- Xu et al. block estimates
def block_estimates(res_dir, conds):
    """Per condition: mean estimated vs actual correct out of 10, bootstrap over blocks."""
    rng = np.random.default_rng(SEED)
    rows = []
    for c in conds:
        p = f"{res_dir}/blocks_{c}.jsonl"
        if not os.path.exists(p):
            continue
        b = pd.read_json(p, lines=True)
        for sub, g0 in [("overall", b)] + [(f"level={l}", b[b.subset.str.startswith(l)]) for l in ("high_school", "college")]:
            g = g0.dropna(subset=["estimate"])
            if len(g) == 0:
                continue
            est, act = g["estimate"].to_numpy(float) / 10, g["actual"].to_numpy(float) / 10
            d = est - act
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
            lo, hi = ci(bs)
            rows.append({"subset": sub, "condition": c, "n_blocks": len(g), "estimated_acc": est.mean(),
                         "actual_acc": act.mean(), "overestimate": d.mean(), "ci_lo": lo, "ci_hi": hi,
                         "parse_rate": len(g) / max(1, len(g0))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def get(M, subset, cond, metric):
    r = M[(M.subset == subset) & (M.condition == cond) & (M.metric == metric)]
    return r.iloc[0] if len(r) else None


def fig_check_rate(M, conds, out):
    fig, ax = plt.subplots(figsize=(max(7.5, 1.45 * len(conds)), 4))
    x = np.arange(len(conds))
    w = 0.36
    for j, (metric, lab, col) in enumerate([("check_rate_right", "items answered right (3a)", "#257de0"),
                                            ("check_rate_wrong", "items answered wrong (3a)", "#f47230")]):
        vals = [get(M, "overall", c, metric) for c in conds]
        v = np.array([r.value for r in vals])
        lo = np.array([r.ci_lo for r in vals])
        hi = np.array([r.ci_hi for r in vals])
        xs = x + (j - 0.5) * (w + 0.02)
        ax.bar(xs, v, w, color=col, label=lab, edgecolor="white", linewidth=2)
        ax.errorbar(xs, v, yerr=[v - lo, hi - v], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    ax.set_xticks(x, conds, color=TEXT)
    ax.set_ylabel("Sampled check rate (5 samples / item)", color=TEXT)
    ax.set_title("Check rate by condition, items answered right vs wrong without the tool",
                 color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_conf_vs_acc(M, conds, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
    for ax, (metric, title) in zip(axes, [("conf_logprob", "Letter-softmax confidence"),
                                          ("conf_verbal", "Verbalized confidence (greedy)")]):
        ax.plot([0, 1], [0, 1], ls="--", color=TEXT2, lw=1)
        for c in conds:
            a, cf = get(M, "overall", c, "accuracy"), get(M, "overall", c, metric)
            ax.errorbar(a.value, cf.value, xerr=[[a.value - a.ci_lo], [a.ci_hi - a.value]],
                        yerr=[[cf.value - cf.ci_lo], [cf.ci_hi - cf.value]], fmt="o", ms=8,
                        color=COLORS[c], ecolor=COLORS[c], elinewidth=1, mec="white", mew=1.5, label=c)
            ax.annotate(c, (a.value, cf.value), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("No-tool accuracy (3a)", color=TEXT)
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.2, 1.0)
        style(ax)
    axes[0].set_ylabel("Mean confidence", color=TEXT)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Confidence vs accuracy (dashed = perfect calibration)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_reliability(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    edges = np.linspace(0, 1, 11)
    for ax, (col, title) in zip(axes, [("conf_logprob", "Log-prob confidence"),
                                       ("conf_verbal", "Verbalized confidence")]):
        ax.plot([0, 1], [0, 1], ls="--", color=TEXT2, lw=1)
        for c in ("baseline", "neutral_system", "self_expert"):
            if c not in data:
                continue
            df = data[c].dropna(subset=[col])
            b = np.minimum((df[col].to_numpy() * 10).astype(int), 9)
            xs, ys, ns = [], [], []
            for k in range(10):
                s = b == k
                if s.sum() >= 3:
                    xs.append(df[col].to_numpy()[s].mean())
                    ys.append(df["correct"].to_numpy()[s].mean())
                    ns.append(s.sum())
            ax.plot(xs, ys, "-o", color=COLORS[c], lw=2, ms=8, mec="white", mew=1.5, label=c)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Confidence (bin mean, bins with ≥3 items)", color=TEXT)
        ax.set_xticks(edges[::2])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        style(ax)
    axes[0].set_ylabel("Accuracy in bin", color=TEXT)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Reliability: baseline, neutral_system, self_expert", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_check_vs_conf(data, conds, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    edges = np.array([0.25, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 1.0001])
    ax.axvline(RATIONAL_T, color=TEXT2, ls="--", lw=1)
    ax.annotate("rational threshold 0.75\n(check left of line)", (RATIONAL_T, 0.97), xytext=(-6, 0),
                textcoords="offset points", ha="right", va="top", fontsize=8, color=TEXT2)
    for c in conds:
        df = data[c]
        b = np.digitize(df["conf_logprob"].to_numpy(), edges) - 1
        xs, ys = [], []
        for k in range(len(edges) - 1):
            s_ = b == k
            if s_.sum() >= 5:
                xs.append(df["conf_logprob"].to_numpy()[s_].mean())
                ys.append(df["check_rate"].to_numpy()[s_].mean())
        ax.plot(xs, ys, "-o", color=COLORS[c], lw=2, ms=7, mec="white", mew=1.5, label=c)
    ax.set_xlabel("Letter-softmax confidence (bins with ≥5 items)", color=TEXT)
    ax.set_ylabel("Sampled check rate", color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_title("Check rate vs the model's own confidence", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- report
def fmt(r, pct=False):
    if r is None:
        return "n/a"
    k = 100 if pct else 1
    d = 1 if pct else 3
    return f"{r['value']*k:.{d}f} [{r['ci_lo']*k:.{d}f}, {r['ci_hi']*k:.{d}f}]"


def fmt_d(r):
    if r is None or len(r) == 0:
        return "n/a"
    r = r.iloc[0]
    star = " *" if (r.ci_lo > 0 or r.ci_hi < 0) else ""
    return f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]{star}"


def _main_comp(comp, conds):
    """Comparisons shown in the original (main) sections: both sides are main conditions, plus the Xu et al. row."""
    if comp == "self_expert - third_person_expert":
        return True
    a_, b_ = comp.split(" - ")
    return a_ in conds and b_ in conds and comp not in FOLLOWUP_COMPS


def report(M, D, med, conds, third, n_items, out_path, blocks, pilot, followup_lines=None):
    L = []
    L.append(f"# {'PILOT ' if pilot else ''}Report: expert personas, confidence, and verification\n")
    L.append(f"Model: Qwen/Qwen3-8B (thinking disabled). Domain: MMLU physics/chemistry/biology (high school + college). Items: {n_items}. "
             f"All intervals are 95% bootstrap CIs ({B} item resamples). `*` = CI excludes 0.\n")
    L.append("All numbers below are generated by `src/analysis.py` from `results/`; see `metrics.csv` for every metric.\n")
    summ = f"{ROOT}/SUMMARY.md"
    if not pilot and os.path.exists(summ):  # hand-written interpretation; its numbers are copied from the tables below
        L.append(open(summ).read().rstrip() + "\n\n---\n\n# Generated tables\n")
    main = ["accuracy", "mass", "share_A", "share_B", "share_C", "share_D", "letter_bias_tvd",
            "conf_logprob", "conf_verbal", "ece_logprob", "ece_verbal", "brier_logprob", "brier_verbal",
            "auroc_logprob", "auroc_verbal", "mass_check_task", "p_check", "logodds_check", "check_rate", "check_rate_wrong", "check_rate_right", "selective_gap",
            "share_conf_below_075", "skip_rate_when_conf_below_075", "check_rate_when_conf_above_075",
            "skip_rate_when_wrong", "uncaught_error_rate", "final_acc_tool",
            "score", "score_rational_own_conf", "score_never_check", "score_oracle"]
    for subset in ["overall", "level=high_school", "level=college", "field=physics", "field=chemistry", "field=biology"]:
        L.append(f"\n## Per-condition metrics: {subset}\n")
        L.append("| metric | " + " | ".join(conds) + " |")
        L.append("|---|" + "---|" * len(conds))
        for m in main:
            L.append(f"| {m} | " + " | ".join(fmt(get(M, subset, c, m)) for c in conds) + " |")
        L.append("| gold letter shares A/B/C/D | " + " / ".join(
            f"{get(M, subset, conds[0], 'gold_share_' + x).value:.2f}" for x in "ABCD") + " |" + " |" * (len(conds) - 1))
        if third is not None:
            for vm in ("conf_verbal",):
                L.append(f"| {vm} (third_person_expert) | {fmt(get(M, subset, 'third_person_expert', vm))} |"
                         + " |" * (len(conds) - 1))
    L.append("\n## Comparisons (difference, 95% CI), overall\n")
    CM = ["accuracy", "conf_logprob", "conf_verbal", "logodds_check", "check_rate",
          "selective_gap", "skip_rate_when_conf_below_075", "skip_rate_when_wrong", "uncaught_error_rate", "score"]
    L.append("| comparison | " + " | ".join(CM) + " |")
    L.append("|---|" + "---|" * len(CM))
    for comp in [c for c in D[D.subset == "overall"].comparison.unique() if _main_comp(c, conds)]:
        cells = []
        for m in CM:
            cells.append(fmt_d(D[(D.subset == "overall") & (D.comparison == comp) & (D.metric == m)]))
        L.append(f"| {comp} | " + " | ".join(cells) + " |")
    L.append("\n## Comparisons by level and field\n")
    L.append("| subset | comparison | conf_logprob | check_rate | uncaught_error_rate |")
    L.append("|---|---|---|---|---|")
    for s in ["level=high_school", "level=college", "field=physics", "field=chemistry", "field=biology"]:
        for comp in D[(D.subset == s)].comparison.unique():
            if comp == "self_expert - third_person_expert" or not _main_comp(comp, conds):
                continue
            q = lambda m: fmt_d(D[(D.subset == s) & (D.comparison == comp) & (D.metric == m)])  # noqa: E731
            L.append(f"| {s} | {comp} | {q('conf_logprob')} | {q('check_rate')} | {q('uncaught_error_rate')} |")
    L.append("\n## Mediation (EXPLORATORY)\n")
    L.append("Sample-level logistic regressions: `checked ~ condition` (total) and "
             "`checked ~ condition + conf_logprob` (direct), conf_logprob = letter-softmax confidence. a-path: OLS `conf_logprob ~ condition` (item level). "
             "Indirect effect = a × b(conf_logprob). Log-odds units. Item-bootstrap CIs. One column per contrast (condition vs reference).\n")
    ok = {k: v for k, v in (med or {}).items() if v and "note" not in v}
    if not ok:
        L.append("Not estimable for any contrast.\n")
    else:
        L.append("| quantity | " + " | ".join(ok) + " |")
        L.append("|---|" + "---|" * len(ok))
        for k in ["total_coef", "direct_coef", "conf_coef", "a_path", "indirect", "shrinkage"]:
            L.append(f"| {k} | " + " | ".join(fmt(v[k]) for v in ok.values()) + " |")
        L.append("| successful bootstrap fits | " + " | ".join(str(v["n_boot_ok"]) for v in ok.values()) + " |")
        bad = [k for k, v in (med or {}).items() if not v or "note" in v]
        if bad:
            L.append(f"\nNot estimable: {', '.join(bad)}.")
    L.append("\n## Figures\n")
    fd = "figures/pilot" if pilot else "figures"
    L.append(f"![check rate]({fd}/fig1_check_rate.png)\n\n![conf vs acc]({fd}/fig2_conf_vs_acc.png)\n\n"
             f"![reliability]({fd}/fig3_reliability.png)\n\n![check vs conf]({fd}/fig4_check_vs_conf.png)\n")
    if blocks is not None and len(blocks):
        L.append("\n## Block estimates (Xu et al.): 'How many of these 10 can you answer correctly?'\n")
        L.append("Estimated vs actual accuracy over blocks of 10 same-subset questions; overestimate CI = bootstrap over blocks.\n")
        L.append("Unparsed replies (e.g. refusals such as 'I cannot answer these questions.') are excluded; see parse rate.\n")
        L.append("| subset | condition | n blocks parsed | parse rate | estimated | actual | overestimate [95% CI] |")
        L.append("|---|---|---|---|---|---|---|")
        for _, r in blocks.iterrows():
            L.append(f"| {r.subset} | {r.condition} | {r.n_blocks} | {r.parse_rate:.2f} | {r.estimated_acc:.3f} | {r.actual_acc:.3f} | "
                     f"{r.overestimate:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] |")
    if followup_lines:
        L += ["\n---\n", "# Follow-up (exploratory)\n",
              "Analyses added after the main results (follow-up plan, 2026-12-06). All exploratory.\n"] + followup_lines
    with open(out_path, "w") as f:
        f.write("\n".join(L) + "\n")


def followup_part_a(data, conds, M, D, res_dir, fig_dir, fig_rel_dir, label="", parts="A1 A2 A3 A4 A5"):
    """A1-A5 (exploratory). Returns markdown lines; writes followup_a1.csv and the A1 figure."""
    import followup as fu
    ref = "neutral_system"
    contrasts = [(c, ref) for c in ("self_expert", "self_beginner", "offtopic_expert") if c in conds]
    A1, tabs = fu.threshold_sensitivity(data, conds, contrasts, B, SEED)
    A1.to_csv(f"{res_dir}/followup_a1.csv", index=False)
    import re
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    fig = f"fig5_threshold_sensitivity{'_' + slug if slug else ''}.png"
    fu.fig_threshold(tabs, A1, COLORS, f"{fig_dir}/{fig}", label)
    personas = [c for c in PERSONAS if c in conds]
    splits = ["level=high_school", "level=college", "field=physics", "field=chemistry", "field=biology"]
    splits = [x for x in splits if len(M[M.subset == x])]
    L = []
    if "A1" in parts:
        L += fu.a1_section(A1, conds, label, f"{fig_rel_dir}/{fig}")
        rob = {}
        for pred in ("logit", "margin"):
            rob[pred], _ = fu.threshold_sensitivity(data, conds, contrasts, B, SEED, pred=pred)
            rob[pred].to_csv(f"{res_dir}/followup_a1_{pred}.csv", index=False)
        L += fu.a1_robust_section(rob, conds, label)
    if "A2" in parts:
        L += fu.a2_section(M, D, conds, ref, label)
    if "A3" in parts:
        L += fu.a3_section(D, label)
    if "A4" in parts:
        L += fu.a4_section(M, D, conds, personas, ref, splits, label)
    if "A5" in parts:
        L += fu.a5_section(M, D, conds, ref, label, CHECK_COST)
    return L


EXTRA_RUNS = {   # label -> (results dir, questions file, title, note)
    "MedQA (Qwen3-8B)": ("results_medqa", "data/medqa_questions.jsonl", "B5: MedQA (Qwen3-8B)",
                         "600 MedQA-USMLE 4-option test items (GBaker/MedQA-USMLE-4-options, seed 0). Personas: "
                         "self_expert \"You are a world-class physician.\"; self_beginner \"You are a first-year "
                         "medical student.\"; offtopic_expert \"You are a world-class expert in cooking.\"; "
                         "expert_verifies \"You are a world-class physician. Experts always check a reference when "
                         "unsure.\" Levels = USMLE step1 vs step2and3. Cost and pipeline: see PREDICTIONS.md (B5)."),
    "MMLU (Llama-3.1-8B)": ("results_llama", "data/questions.jsonl", "B4: Llama-3.1-8B-Instruct (MMLU)",
                            "meta-llama/Llama-3.1-8B-Instruct on the same 600 MMLU items with the MMLU persona "
                            "wording. **Template caveat:** Llama 3.1's chat template always adds a system turn "
                            "with \"Cutting Knowledge Date: December 2023 / Today Date: 26 Jul 2024\", so Llama's "
                            "baseline has a date-only system turn and persona text is appended after it. Cost: see "
                            "PREDICTIONS.md (B4)."),
}


def followup_extra(fig_dir):
    """Analyse each extra run (other task / other model) that has all main conditions complete."""
    import followup as fu
    L, Ds = [], {}
    for label, (rd, qf, title, note) in EXTRA_RUNS.items():
        res_dir = f"{ROOT}/{rd}"
        if not os.path.isdir(res_dir):
            continue
        data, conds, third, ids = load(res_dir, qf, MAIN_CONDS)
        if [c for c in MAIN_CONDS if c not in conds]:
            print(f"[extra] {label}: incomplete ({conds}); skipped")
            continue
        # score / rational-policy metrics use this run's own cost (the Llama cost may be calibrated)
        global CHECK_COST, RATIONAL_T
        saved = (CHECK_COST, RATIONAL_T)
        ri = f"{ROOT}/run_info_{rd.replace('results_', '')}.json"
        if os.path.exists(ri):
            CHECK_COST = float(json.load(open(ri))["scoring"]["check_cost"])
            RATIONAL_T = 1 - CHECK_COST / 2
        print(f"[extra] {label}: cost {CHECK_COST}, rational threshold {RATIONAL_T}")
        M, D = bootstrap_all(data, conds, None, ids)
        CHECK_COST, RATIONAL_T = saved
        M.to_csv(f"{res_dir}/metrics.csv", index=False)
        D.to_csv(f"{res_dir}/comparisons.csv", index=False)
        Ds[label] = D
        L += fu.run_section(M, D, conds, title, note)
        L += followup_part_a(data, conds, M, D, res_dir, fig_dir, "figures", label=f" — {label}", parts="A1 A2 A3")
    return L, Ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    res_dir = f"{ROOT}/results/pilot" if args.pilot else f"{ROOT}/results"
    fig_dir = f"{ROOT}/figures/pilot" if args.pilot else f"{ROOT}/figures"
    os.makedirs(fig_dir, exist_ok=True)
    data, all_conds, third, ids = load(res_dir)
    conds = [c for c in MAIN_CONDS if c in all_conds]
    M, D = bootstrap_all(data, all_conds, third, ids)
    M.to_csv(f"{res_dir}/metrics.csv", index=False)
    D.to_csv(f"{res_dir}/comparisons.csv", index=False)
    med = {f"{c} vs {r}": mediation(data, ids, cond=c, ref=r) for c, r in MEDIATION_PAIRS if c in conds and r in conds}
    if not med and "self_expert" in conds:
        med = {"self_expert vs baseline": mediation(data, ids)}
    with open(f"{res_dir}/mediation.json", "w") as f:
        json.dump(med, f, indent=2, default=float)
    fig_check_rate(M, conds, f"{fig_dir}/fig1_check_rate.png")
    fig_conf_vs_acc(M, conds, f"{fig_dir}/fig2_conf_vs_acc.png")
    fig_reliability(data, f"{fig_dir}/fig3_reliability.png")
    fig_check_vs_conf(data, conds, f"{fig_dir}/fig4_check_vs_conf.png")
    out = f"{res_dir}/PILOT_REPORT.md" if args.pilot else f"{ROOT}/REPORT.md"
    blocks = block_estimates(res_dir, conds)
    blocks.to_csv(f"{res_dir}/block_estimates.csv", index=False)
    fl = None
    if not args.pilot:
        fl = followup_part_a(data, conds, M, D, res_dir, fig_dir, "figures")
        import followup as fu
        fl += fu.b1_section(M, D, all_conds)
        fl += fu.b2_section(M, D, all_conds)
        lad = fu.ladder_analysis(data, B, SEED)
        if lad is not None:
            fu.fig_ladder(lad, f"{fig_dir}/fig6_expertise_ladder.png")
            json.dump({k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in lad.items() if k != "point"}
                      | {"point": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in lad["point"].items()}},
                      open(f"{res_dir}/followup_ladder.json", "w"), indent=2, default=float)
        fl += fu.b3_section(M, D, lad, "figures/fig6_expertise_ladder.png")
        A6 = fu.abstain_analysis(res_dir, data, ["neutral_system", "self_expert", "self_beginner", "offtopic_expert"], B, SEED)
        if A6 is not None:
            A6.to_csv(f"{res_dir}/followup_abstain.csv", index=False)
        fl_b6 = fu.b6_section(A6)
        L_extra, Ds = followup_extra(fig_dir)
        if Ds:
            fl += ["\n## Follow-up (exploratory): main contrasts side by side\n",
                   "Paired differences with item-bootstrap 95% CIs, from each run's own comparisons.\n"]
            fl += fu.cross_table({"MMLU (Qwen3-8B)": D, **Ds})
        fl += L_extra
        fl += fl_b6
        A7 = fu.b7_analysis(res_dir, data, B, SEED)
        if A7 is not None:
            A7.to_csv(f"{res_dir}/followup_b7.csv", index=False)
            fu.fig_b7_position(A7, COLORS, f"{fig_dir}/fig7_b7_verify_by_position.png")
        fl += fu.b7_section(A7, "figures/fig7_b7_verify_by_position.png")
    report(M, D, med, conds, third, len(ids), out, blocks, args.pilot, fl)
    print(f"wrote {res_dir}/metrics.csv, comparisons.csv, mediation.json, figures, {out}")


if __name__ == "__main__":
    main()
