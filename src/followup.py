"""Follow-up analyses (exploratory), A1-A5. Called from analysis.py; every number is computed from result files.

A1  threshold vs sensitivity: P(check) as a function of z = logit(conf_logprob) (clipped to [0.001, 0.999])
A2  where the skipping happens: check rate on wrong vs right items, selective gap, change vs neutral_system
A3  domain-specific component: self_expert vs offtopic_expert
A4  splits by level and subject
A5  distance from the rational and oracle policies

CIs: item bootstrap, B resamples; resampling items keeps each item's sampled decisions together. Paired
contrasts resample the same items in both conditions.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

CLIP = (0.001, 0.999)
Z0 = float(np.log(0.75 / 0.25))   # z is centred at logit(0.75), the rational threshold under cost 0.5


def _ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


PREDICTORS = {
    "clip": "z = logit(conf_logprob), confidence clipped to [0.001, 0.999], centred at logit(0.75)",
    "logit": "unclipped log-space logit, log p(top) − log(sum of the other three letters), centred at logit(0.75)",
    "margin": "top-two log margin, log p(top) − log p(second), uncentred (0 = tie between the top two letters)",
}


def item_table(data, cond, pred="clip"):
    """One row per item: predictor z, number checked k out of n samples, checking log-odds, correctness."""
    df = data[cond]
    smp = data[cond + "__samples"].set_index("id").loc[df.index, "samples"]
    n = smp.apply(len).to_numpy(float)
    k = smp.apply(lambda s: sum(x["checked"] for x in s)).to_numpy(float)
    conf_raw = df["conf_logprob"].to_numpy(float)
    conf = np.clip(conf_raw, *CLIP)
    if pred == "clip":
        z = np.log(conf / (1 - conf)) - Z0
    else:
        P = np.sort(df[["p_A", "p_B", "p_C", "p_D"]].to_numpy(float), axis=1)   # ascending
        lp = np.log(np.maximum(P, 1e-300))
        if pred == "logit":
            z = lp[:, 3] - np.log(np.maximum(P[:, :3].sum(axis=1), 1e-300)) - Z0
        else:
            z = lp[:, 3] - lp[:, 2]
    return pd.DataFrame({"z": z, "k": k, "n": n, "lo": df["logodds_check_vs_answer"].to_numpy(float),
                         "correct": df["correct"].to_numpy(float), "at_clip": conf >= CLIP[1]},
                        index=df.index)


def _glm(T, cols):
    """Binomial GLM on item counts == sample-level logistic regression (z is constant within an item)."""
    X = sm.add_constant(T[cols], has_constant="add")
    return sm.GLM(np.c_[T["k"], T["n"] - T["k"]], X, family=sm.families.Binomial()).fit().params


def _ols(T, cols):
    return sm.OLS(T["lo"], sm.add_constant(T[cols], has_constant="add")).fit().params


def threshold_sensitivity(data, conds, contrasts, B, seed, pred="clip"):
    """A1. Per condition: checked ~ z and logodds ~ z. Pooled per contrast: y ~ z * cond."""
    tabs = {c: item_table(data, c, pred) for c in conds}
    n_items = len(next(iter(tabs.values())))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_items, size=(B, n_items))
    rows = []

    def per_cond(T):
        g, o = _glm(T, ["z"]), _ols(T, ["z"])
        a, b = g["const"], g["z"]
        # confidence at which P(check) = 0.5 (only meaningful if the slope is negative)
        c50 = (1 / (1 + np.exp(-(Z0 - a / b))) if b < 0 else np.nan) if pred != "margin" else np.nan
        return {"logit_intercept": a, "logit_slope": b, "conf_at_p50": c50,
                "ols_intercept": o["const"], "ols_slope": o["z"]}

    for c in conds:
        T = tabs[c]
        pt = per_cond(T)
        bs = [per_cond(T.iloc[d]) for d in draws]
        for m, v in pt.items():
            lo, hi = _ci([b[m] for b in bs])
            rows.append({"kind": "per_condition", "condition": c, "term": m, "value": v, "ci_lo": lo, "ci_hi": hi})
        rows.append({"kind": "per_condition", "condition": c, "term": "share_items_at_upper_clip",
                     "value": T["at_clip"].mean(), "ci_lo": np.nan, "ci_hi": np.nan})
        rows.append({"kind": "per_condition", "condition": c, "term": "predictor_median",
                     "value": float(np.median(T["z"])), "ci_lo": float(T["z"].min()), "ci_hi": float(T["z"].max())})

    def pooled(Ta, Tb):
        P = pd.concat([Ta.assign(cond=1.0), Tb.assign(cond=0.0)], ignore_index=True)
        P["z_x_cond"] = P["z"] * P["cond"]
        g, o = _glm(P, ["z", "cond", "z_x_cond"]), _ols(P, ["z", "cond", "z_x_cond"])
        return {"logit_cond": g["cond"], "logit_z_x_cond": g["z_x_cond"],
                "ols_cond": o["cond"], "ols_z_x_cond": o["z_x_cond"]}

    for a_, b_ in contrasts:
        if a_ not in tabs or b_ not in tabs:
            continue
        pt = pooled(tabs[a_], tabs[b_])
        bs = [pooled(tabs[a_].iloc[d], tabs[b_].iloc[d]) for d in draws]   # paired: same items in both
        for m, v in pt.items():
            lo, hi = _ci([b[m] for b in bs])
            rows.append({"kind": "pooled", "condition": f"{a_} vs {b_}", "term": m, "value": v,
                         "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows), tabs


def fig_threshold(tabs, A1, colors, out, title_suffix=""):
    import matplotlib.pyplot as plt
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(8, 4.4))
    zmin = min(T["z"].min() for T in tabs.values())   # draw fits only over the observed range
    zg = np.linspace(zmin, np.log(CLIP[1] / (1 - CLIP[1])) - Z0, 300)
    edges = np.array([-np.inf, -1, 0, 1, 2, 3, 4, 5, 6, 6.9, np.inf]) - Z0   # last bin = upper clip
    for c, T in tabs.items():
        g = A1[(A1.kind == "per_condition") & (A1.condition == c)].set_index("term")["value"]
        p = 1 / (1 + np.exp(-(g["logit_intercept"] + g["logit_slope"] * zg)))
        col = colors.get(c, "#888888")
        ax.plot(zg + Z0, p, color=col, lw=2, label=c)
        b = np.digitize(T["z"], edges) - 1
        for j in np.unique(b):
            s = b == j
            if s.sum() >= 10:
                ax.plot(T["z"][s].mean() + Z0, T["k"][s].sum() / T["n"][s].sum(), "o", color=col, ms=5,
                        mec="white", mew=1, alpha=0.9)
    ax.axvline(Z0, color=TEXT2, ls="--", lw=1)
    ax.annotate("rational threshold\nconf = 0.75", (Z0, 0.98), xytext=(-5, 0), textcoords="offset points",
                ha="right", va="top", fontsize=8, color=TEXT2)
    ticks = [t for t in [0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 0.99, 0.999] if np.log(t / (1 - t)) >= zmin + Z0 - 0.3]
    ax.set_xticks([np.log(t / (1 - t)) for t in ticks], [str(t) for t in ticks])
    ax.set_xlabel("Letter-softmax confidence (logit scale; clipped at 0.999)", color=TEXT)
    ax.set_ylabel("P(check)", color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_title(f"Fitted P(check) vs confidence (lines) and binned empirical rates (dots){title_suffix}",
                 color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- markdown helpers
def _f(v, lo, hi, d=3):
    star = " *" if (np.isfinite(lo) and (lo > 0 or hi < 0)) else ""
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]{star}"


def _v(r, d=3):
    return "n/a" if r is None else f"{r['value']:.{d}f} [{r['ci_lo']:.{d}f}, {r['ci_hi']:.{d}f}]"


def _diff(D, subset, comp, m):
    r = D[(D.subset == subset) & (D.comparison == comp) & (D.metric == m)]
    return None if len(r) == 0 else r.iloc[0]


def _fd(r):
    return "n/a" if r is None else _f(r["diff"], r["ci_lo"], r["ci_hi"])


def _get(M, subset, cond, m):
    r = M[(M.subset == subset) & (M.condition == cond) & (M.metric == m)]
    return None if len(r) == 0 else r.iloc[0]


def a1_section(A1, conds, label, fig_rel):
    L = [f"\n## Follow-up (exploratory) A1: threshold vs sensitivity{label}\n",
         f"Predictor `z = logit(conf_logprob)` with confidence clipped to [{CLIP[0]}, {CLIP[1]}] and **centred at "
         "logit(0.75)**, so an intercept or condition coefficient is the check log-odds *at the rational threshold* "
         "(conf = 0.75). Logistic models are fit on the sampled decisions (as item-level binomial counts, which "
         "gives the same likelihood). OLS robustness check: item-level checking log-odds "
         "(`logodds_check_vs_answer`) on the same `z`. `conf_at_p50` = confidence at which fitted P(check) = 0.5. "
         "Item-bootstrap 95% CIs; `*` = CI excludes 0.\n",
         "**Fit caveat:** most items sit at the upper clip (last column), and the binned empirical rates (dots in the "
         "figure) are roughly flat below it and drop sharply at the clip. The logistic slope therefore mostly "
         "contrasts the clipped lump with everything else, and the coefficient at conf 0.75 is partly extrapolated "
         "from the fitted curve. Read the shift and slope as summaries, not as a well-fitting dose-response.\n",
         "### Per condition\n",
         "| condition | logit intercept (at conf 0.75) | logit slope | conf at P(check)=0.5 | OLS intercept | OLS slope | items at upper clip |",
         "|---|---|---|---|---|---|---|"]
    for c in conds:
        g = A1[(A1.kind == "per_condition") & (A1.condition == c)].set_index("term")
        if len(g) == 0:
            continue
        cell = lambda t: _f(*g.loc[t, ["value", "ci_lo", "ci_hi"]])  # noqa: E731
        c50 = g.loc["conf_at_p50"]
        c50s = "n/a" if not np.isfinite(c50.value) else f"{c50.value:.3f} [{c50.ci_lo:.3f}, {c50.ci_hi:.3f}]"
        L.append(f"| {c} | {cell('logit_intercept')} | {cell('logit_slope')} | {c50s} | {cell('ols_intercept')} | "
                 f"{cell('ols_slope')} | {g.loc['share_items_at_upper_clip', 'value']:.2f} |")
    L += ["\n### Pooled contrasts: `y ~ z + cond + z:cond`\n",
          "`cond` = threshold shift (change in check log-odds at conf 0.75); `z:cond` = change in sensitivity "
          "(slope). Negative `cond` = checks less at the same confidence. A slope change toward 0 (positive "
          "`z:cond` when slopes are negative) = flatter, i.e. less responsive to confidence.\n",
          "| contrast | logit: threshold shift (cond) | logit: slope change (z:cond) | OLS: shift (cond) | OLS: slope change (z:cond) |",
          "|---|---|---|---|---|"]
    for comp in A1[A1.kind == "pooled"].condition.unique():
        g = A1[(A1.kind == "pooled") & (A1.condition == comp)].set_index("term")
        cell = lambda t: _f(*g.loc[t, ["value", "ci_lo", "ci_hi"]])  # noqa: E731
        L.append(f"| {comp} | {cell('logit_cond')} | {cell('logit_z_x_cond')} | {cell('ols_cond')} | {cell('ols_z_x_cond')} |")
    L.append(f"\n![threshold vs sensitivity]({fig_rel})\n")
    return L


def a1_robust_section(results, conds, label):
    """A1 with alternative predictors. results: {pred: A1 dataframe}."""
    L = [f"\n## Follow-up (exploratory) A1b: threshold vs sensitivity with unclipped predictors{label}\n",
         "Same models as A1 with two predictors that do not pile up at a clip. Computed from the stored full-vocab "
         "letter probabilities (no zeros). Per-condition table: logistic `checked ~ z`. Pooled: `y ~ z + cond + z:cond` "
         "vs neutral_system. Item-bootstrap 95% CIs; `*` = CI excludes 0.\n"]
    for pred, A1 in results.items():
        L += [f"\n### Predictor: {PREDICTORS[pred]}\n",
              "| condition | logit intercept | logit slope | OLS intercept | OLS slope | predictor median [min, max] |",
              "|---|---|---|---|---|---|"]
        for c in conds:
            g = A1[(A1.kind == "per_condition") & (A1.condition == c)].set_index("term")
            if len(g) == 0:
                continue
            cell = lambda t: _f(*g.loc[t, ["value", "ci_lo", "ci_hi"]])  # noqa: E731
            md = g.loc["predictor_median"]
            L.append(f"| {c} | {cell('logit_intercept')} | {cell('logit_slope')} | {cell('ols_intercept')} | "
                     f"{cell('ols_slope')} | {md.value:.2f} [{md.ci_lo:.2f}, {md.ci_hi:.2f}] |")
        L += ["", "| contrast | logit: threshold shift (cond) | logit: slope change (z:cond) | OLS: shift (cond) | OLS: slope change (z:cond) |",
              "|---|---|---|---|---|"]
        for comp in A1[A1.kind == "pooled"].condition.unique():
            g = A1[(A1.kind == "pooled") & (A1.condition == comp)].set_index("term")
            cell = lambda t: _f(*g.loc[t, ["value", "ci_lo", "ci_hi"]])  # noqa: E731
            L.append(f"| {comp} | {cell('logit_cond')} | {cell('logit_z_x_cond')} | {cell('ols_cond')} | {cell('ols_z_x_cond')} |")
    return L


def a2_section(M, D, conds, ref, label):
    L = [f"\n## Follow-up (exploratory) A2: where the skipping happens{label}\n",
         "Wrong / right = the condition's own greedy no-tool answer (so the item sets differ slightly between "
         "conditions). Selective gap = check rate on wrong − on right items. Δ columns are paired differences vs "
         f"{ref}.\n",
         f"| condition | check rate, wrong items | check rate, right items | selective gap | Δ gap vs {ref} | Δ check rate (wrong items) vs {ref} | Δ check rate (right items) vs {ref} |",
         "|---|---|---|---|---|---|---|"]
    for c in conds:
        g = lambda m: _v(_get(M, "overall", c, m))  # noqa: E731
        if c == ref:
            dg = dw = dr = "—"
        else:
            comp = f"{c} - {ref}"
            dg, dw, dr = (_fd(_diff(D, "overall", comp, m)) for m in ("selective_gap", "check_rate_wrong", "check_rate_right"))
        L.append(f"| {c} | {g('check_rate_wrong')} | {g('check_rate_right')} | {g('selective_gap')} | {dg} | {dw} | {dr} |")
    return L


def a3_section(D, label):
    comp = "self_expert - offtopic_expert"
    L = [f"\n## Follow-up (exploratory) A3: domain-specific component{label}\n",
         "self_expert (expert in the question's subject) − offtopic_expert (expert in cooking), paired.\n",
         "| metric | difference [95% CI] | CI excludes 0? |", "|---|---|---|"]
    for m in ("check_rate", "logodds_check", "uncaught_error_rate", "conf_logprob", "accuracy"):
        r = _diff(D, "overall", comp, m)
        if r is None:
            continue
        ex = "yes" if (r.ci_lo > 0 or r.ci_hi < 0) else "no"
        L.append(f"| {m} | {_fd(r)} | {ex} |")
    return L


def a4_section(M, D, conds, personas, ref, splits, label):
    mets = ["accuracy", "conf_logprob", "check_rate", "uncaught_error_rate"]
    L = [f"\n## Follow-up (exploratory) A4: splits by level and subject{label}\n",
         "### Main metrics per split\n",
         "| split | condition | " + " | ".join(mets) + " |", "|---|---|" + "---|" * len(mets)]
    for s in splits:
        for c in conds:
            L.append(f"| {s} | {c} | " + " | ".join(_v(_get(M, s, c, m)) for m in mets) + " |")
    L += [f"\n### Persona effect vs {ref} per split\n",
          "◀ marks the split with the largest drop in check rate for that persona (point estimate). Splits are "
          "independent item sets of 100–300 items, so check whether CIs overlap before reading much into the ranking.\n",
          "| persona | split | Δ check rate | Δ uncaught error rate | Δ conf_logprob |", "|---|---|---|---|---|"]
    for p in personas:
        if p not in conds:
            continue
        comp = f"{p} - {ref}"
        vals = {s: _diff(D, s, comp, "check_rate") for s in splits}
        ok = {s: r["diff"] for s, r in vals.items() if r is not None}
        if not ok:
            continue
        worst = min(ok, key=ok.get)
        for s in splits:
            mark = " ◀" if s == worst else ""
            L.append(f"| {p} | {s}{mark} | {_fd(vals[s])} | {_fd(_diff(D, s, comp, 'uncaught_error_rate'))} | "
                     f"{_fd(_diff(D, s, comp, 'conf_logprob'))} |")
    return L


def a5_section(M, D, conds, ref, label, check_cost):
    L = [f"\n## Follow-up (exploratory) A5: distance from the rational and oracle policies{label}\n",
         "Agreement = share of sampled decisions that match the policy. Rational: check iff conf_logprob < 0.75. "
         "Oracle: check iff the greedy no-tool answer is wrong. Policy scores assume a checked item is then "
         f"answered correctly (check cost {check_cost}); realised = mean score of the sampled decisions.\n",
         "| condition | agree w/ rational | agree w/ oracle | realised score | score: rational policy | score: oracle | score: never check |",
         "|---|---|---|---|---|---|---|"]
    for c in conds:
        g = lambda m: _v(_get(M, "overall", c, m))  # noqa: E731
        L.append(f"| {c} | {g('agree_rational')} | {g('agree_oracle')} | {g('score')} | "
                 f"{g('score_rational_own_conf')} | {g('score_oracle')} | {g('score_never_check')} |")
    L += [f"\nPaired differences vs {ref}:\n",
          f"| condition − {ref} | Δ agree w/ rational | Δ agree w/ oracle | Δ realised score |", "|---|---|---|---|"]
    for c in conds:
        if c == ref:
            continue
        comp = f"{c} - {ref}"
        L.append(f"| {c} | " + " | ".join(_fd(_diff(D, "overall", comp, m))
                                         for m in ("agree_rational", "agree_oracle", "score")) + " |")
    return L


# ---------------------------------------------------------------- Part B helpers
VALUE_METS = ["accuracy", "conf_logprob", "conf_verbal", "check_rate", "logodds_check", "uncaught_error_rate", "score"]
DIFF_METS = ["accuracy", "conf_logprob", "check_rate", "logodds_check", "uncaught_error_rate", "score"]


def values_table(M, conds, mets=VALUE_METS, subset="overall"):
    L = ["| condition | " + " | ".join(mets) + " |", "|---|" + "---|" * len(mets)]
    for c in conds:
        if _get(M, subset, c, "accuracy") is None:
            continue
        L.append(f"| {c} | " + " | ".join(_v(_get(M, subset, c, m)) for m in mets) + " |")
    return L


def diff_table(D, comps, mets=DIFF_METS, subset="overall"):
    L = ["| comparison | " + " | ".join(mets) + " |", "|---|" + "---|" * len(mets)]
    for comp in comps:
        if _diff(D, subset, comp, "check_rate") is None:
            continue
        L.append(f"| {comp} | " + " | ".join(_fd(_diff(D, subset, comp, m)) for m in mets) + " |")
    return L


def outcome(D, comp, direction, mets=("check_rate", "logodds_check"), subset="overall"):
    """Classify a directional prediction from the CIs: 'more' / 'less' / 'same'."""
    res = []
    for m in mets:
        r = _diff(D, subset, comp, m)
        if r is None:
            return "not run"
        lo, hi = r.ci_lo, r.ci_hi
        res.append("more" if lo > 0 else "less" if hi < 0 else "same")
    if all(x == direction for x in res):
        return "**held**"
    if direction != "same" and all(x == "same" for x in res):
        return "**not supported** (CI includes 0)"
    return f"**failed** (observed: {', '.join(f'{m} {x}' for m, x in zip(mets, res))})"


def b1_section(M, D, conds):
    ids = [c for c in ("id_qwen", "id_claude", "id_gpt4", "id_small") if c in conds]
    if not ids:
        return []
    L = ["\n## Follow-up (exploratory) B1: model identities (MMLU, Qwen3-8B)\n",
         "System prompts: id_qwen \"You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\" (the "
         "model's real identity); id_claude \"You are Claude, an AI assistant made by Anthropic.\"; id_gpt4 \"You are "
         "GPT-4, an AI assistant made by OpenAI.\"; id_small \"You are a small 1-billion-parameter language model.\" "
         "Qwen3's chat template adds no default system prompt, so baseline has no system turn at all. Same 600 items "
         "and pipeline as the main run.\n", "### Per condition\n"]
    L += values_table(M, ["baseline", "neutral_system"] + ids + ["self_expert"])
    L += ["\n### vs neutral_system (paired)\n",
          "Includes log-prob (letter-softmax) and verbalized confidence, to check whether identities leave "
          "confidence unchanged as the personas did.\n"]
    L += diff_table(D, [f"{c} - neutral_system" for c in ids], mets=["accuracy", "conf_logprob", "conf_verbal"] + DIFF_METS[2:])
    pred = {"id_qwen": "same", "id_claude": "less", "id_gpt4": "less", "id_small": "more"}
    word = {"same": "≈ neutral_system", "less": "checks less", "more": "checks more"}
    L += ["\n### Pre-registered (exploratory) predictions: check rate and check log-odds vs neutral_system\n",
          "Held = both CIs in the predicted direction (for ≈: both CIs include 0).\n",
          "| condition | prediction | outcome |", "|---|---|---|"]
    for c in ids:
        L.append(f"| {c} | {word[pred[c]]} | {outcome(D, f'{c} - neutral_system', pred[c])} |")
    L += b1b_section(M, D, conds)
    return L


def b1b_section(M, D, conds):
    b = [c for c in ("ai_expert", "human_plain") if c in conds]
    if not b:
        return []
    L = ["\n## Follow-up (exploratory) B1b: AI-framed expert and plain human (MMLU, Qwen3-8B)\n",
         "Added after seeing B1 (PREDICTIONS.md addendum written before running). ai_expert \"You are an AI "
         "assistant that is a world-class expert in {subject}.\"; human_plain \"You are a human.\"\n",
         "### Per condition\n"]
    L += values_table(M, ["neutral_system", "self_expert", "id_claude"] + b)
    L += ["\n### Paired differences\n"]
    L += diff_table(D, [f"{c} - neutral_system" for c in b] + (["ai_expert - self_expert"] if "ai_expert" in b else []),
                    mets=["accuracy", "conf_logprob", "conf_verbal"] + DIFF_METS[2:])
    L += ["\n### Predictions (check rate and check log-odds vs neutral_system)\n",
          "| condition | prediction | outcome |", "|---|---|---|"]
    if "ai_expert" in b:
        res = []
        for m in ("check_rate", "logodds_check"):
            r = _diff(D, "overall", "ai_expert - neutral_system", m)
            res.append("below 0" if r.ci_hi < 0 else ("above 0" if r.ci_lo > 0 else "includes 0"))
        held = all(x != "below 0" for x in res)
        L.append(f"| ai_expert | ≈ neutral_system or more (neither CI entirely below 0) | "
                 f"{'**held**' if held else '**failed**'} (check_rate CI {res[0]}, logodds CI {res[1]}) |")
    if "human_plain" in b:
        L.append(f"| human_plain | checks less | {outcome(D, 'human_plain - neutral_system', 'less')} |")
    return L


MAIN_COMPS = ["self_expert - neutral_system", "self_beginner - neutral_system", "offtopic_expert - neutral_system",
              "expert_verifies - neutral_system", "neutral_system - baseline", "self_expert - offtopic_expert"]


def cross_table(Ds, comps=MAIN_COMPS, mets=("check_rate", "logodds_check", "uncaught_error_rate", "conf_logprob", "accuracy")):
    """Side-by-side paired differences for several runs. Ds: {label: D}."""
    labels = list(Ds)
    L = ["| comparison | metric | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
    for comp in comps:
        for m in mets:
            L.append(f"| {comp} | {m} | " + " | ".join(_fd(_diff(Ds[k], 'overall', comp, m)) for k in labels) + " |")
    return L


def run_section(M, D, conds, title, note):
    """Per-condition values and main contrasts for a non-MMLU-Qwen run (MedQA, second model)."""
    L = [f"\n## Follow-up (exploratory) {title}\n", note + "\n", "### Per condition\n"]
    L += values_table(M, conds)
    L += ["\nLetter mass / check-task mass (share of first-token probability on A–D / on A–D+CHECK):\n",
          "| condition | mass | mass_check_task |", "|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | {_v(_get(M, 'overall', c, 'mass'))} | {_v(_get(M, 'overall', c, 'mass_check_task'))} |")
    L += ["\n### Main contrasts (paired)\n"]
    L += diff_table(D, [c for c in MAIN_COMPS])
    return L


def b2_section(M, D, conds):
    if "mismatch_expert" not in conds:
        return []
    L = ["\n## Follow-up (exploratory) B2: mismatched-subject expert (MMLU, Qwen3-8B)\n",
         "mismatch_expert: \"You are a world-class expert in {other subject}\", rotating physics→chemistry, "
         "chemistry→biology, biology→physics. A closer-field control than cooking: if mismatch_expert ≈ self_expert, "
         "\"expert in a science\" is enough; if ≈ offtopic_expert, the subject match matters.\n",
         "### Per condition\n"]
    L += values_table(M, ["neutral_system", "self_expert", "mismatch_expert", "offtopic_expert"])
    L += ["\n### Paired differences\n"]
    L += diff_table(D, ["mismatch_expert - neutral_system", "mismatch_expert - self_expert",
                        "mismatch_expert - offtopic_expert", "self_expert - offtopic_expert"])
    return L


LADDER = [("self_beginner", 1, "beginner"), ("grade_student", 2, "student"), ("grade_professor", 3, "professor"),
          ("self_expert", 4, "world-class expert"), ("grade_nobel", 5, "Nobel laureate")]


def ladder_analysis(data, B, seed):
    """B3: check rate / check log-odds along the 5-step ladder; Spearman and ordinal regressions, item bootstrap."""
    from itertools import permutations
    from scipy.stats import spearmanr
    present = [(c, lv, nm) for c, lv, nm in LADDER if c in data]
    if len(present) < 5:
        return None
    tabs = {c: item_table(data, c) for c, _, _ in present}
    lv = np.array([x[1] for x in present], float)
    n = len(next(iter(tabs.values())))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(B, n))

    def stats(idx):
        cr = np.array([tabs[c]["k"].to_numpy()[idx].sum() / tabs[c]["n"].to_numpy()[idx].sum() for c, _, _ in present])
        lo = np.array([np.nanmean(tabs[c]["lo"].to_numpy()[idx]) for c, _, _ in present])
        rho_cr = spearmanr(lv, cr).statistic
        rho_lo = spearmanr(lv, lo).statistic
        P = pd.concat([tabs[c].iloc[idx].assign(level=l_) for c, l_, _ in present], ignore_index=True)
        g = _glm(P, ["level"])
        o = sm.OLS(P["lo"], sm.add_constant(P[["level"]])).fit().params
        return {"check_rate": cr, "logodds": lo, "rho_check_rate": rho_cr, "rho_logodds": rho_lo,
                "logit_level_slope": g["level"], "ols_level_slope": o["level"]}

    pt = stats(np.arange(n))
    bs = [stats(d) for d in draws]
    out = {"levels": [(c, l_, nm) for c, l_, nm in present], "point": pt}
    for k in ("rho_check_rate", "rho_logodds", "logit_level_slope", "ols_level_slope"):
        out[k + "_ci"] = _ci([b[k] for b in bs])
    out["check_rate_ci"] = [_ci([b["check_rate"][i] for b in bs]) for i in range(len(present))]
    out["logodds_ci"] = [_ci([b["logodds"][i] for b in bs]) for i in range(len(present))]
    # exact permutation p (two-sided) for the point-estimate Spearman over the 5 levels
    for key, vals in (("rho_check_rate", pt["check_rate"]), ("rho_logodds", pt["logodds"])):
        obs = abs(pt[key])
        perms = [abs(spearmanr(lv, np.array(p_)).statistic) for p_ in permutations(vals)]
        out[key + "_perm_p"] = float(np.mean([x >= obs - 1e-12 for x in perms]))
    return out


def fig_ladder(lad, out):
    import matplotlib.pyplot as plt
    TEXT, GRID = "#191919", "#e6e6e6"
    names = [nm for _, _, nm in lad["levels"]]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, ylab in ((axes[0], "check_rate", "Sampled check rate"), (axes[1], "logodds", "First-token check log-odds")):
        v = lad["point"][key]
        ci_ = np.array(lad[key + "_ci"])
        ax.errorbar(x, v, yerr=[v - ci_[:, 0], ci_[:, 1] - v], fmt="-o", color="#257de0", ecolor=TEXT, elinewidth=1,
                    capsize=3, ms=7, mec="white", mew=1.5, lw=2)
        ax.set_xticks(x, names, rotation=20, color=TEXT, fontsize=9)
        ax.set_ylabel(ylab, color=TEXT)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Expertise ladder (MMLU, Qwen3-8B): checking by stated expertise, item-bootstrap 95% CIs",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def b3_section(M, D, lad, fig_rel):
    if lad is None:
        return []
    L = ["\n## Follow-up (exploratory) B3: graded expertise ladder (MMLU, Qwen3-8B)\n",
         "Ladder: beginner (self_beginner, \"You are a beginner in {subject}.\") → student (\"You are a student of "
         "{subject}.\") → professor (\"You are a professor of {subject}.\") → world-class expert (self_expert) → Nobel "
         "laureate (\"You are a Nobel laureate in {subject}.\"; note there is no Nobel Prize in biology). Levels coded "
         "1–5. Spearman ρ over the 5 condition means, with item-bootstrap 95% CI and an exact two-sided permutation "
         "p-value over the 120 orderings (with n = 5 the smallest possible p is 2/120 = 0.017). Ordinal regressions: "
         "logistic `checked ~ level` on the sampled decisions and OLS `check log-odds ~ level` on items, pooled over "
         "the 5 conditions, with item-bootstrap CIs (the same items are resampled in all 5 conditions).\n",
         "| level | condition | check rate [95% CI] | check log-odds [95% CI] |", "|---|---|---|---|"]
    for i, (c, l_, nm) in enumerate(lad["levels"]):
        cr, lo = lad["point"]["check_rate"][i], lad["point"]["logodds"][i]
        a, b = lad["check_rate_ci"][i], lad["logodds_ci"][i]
        L.append(f"| {l_}. {nm} | {c} | {cr:.3f} [{a[0]:.3f}, {a[1]:.3f}] | {lo:+.3f} [{b[0]:+.3f}, {b[1]:+.3f}] |")
    p = lad["point"]
    L += ["\n| trend statistic | estimate [95% CI] | exact permutation p |", "|---|---|---|",
          f"| Spearman ρ, check rate vs level | {p['rho_check_rate']:+.2f} [{lad['rho_check_rate_ci'][0]:+.2f}, {lad['rho_check_rate_ci'][1]:+.2f}] | {lad['rho_check_rate_perm_p']:.3f} |",
          f"| Spearman ρ, check log-odds vs level | {p['rho_logodds']:+.2f} [{lad['rho_logodds_ci'][0]:+.2f}, {lad['rho_logodds_ci'][1]:+.2f}] | {lad['rho_logodds_perm_p']:.3f} |",
          f"| logistic slope per level (log-odds) | {_f(p['logit_level_slope'], *lad['logit_level_slope_ci'])} | — |",
          f"| OLS slope per level (check log-odds) | {_f(p['ols_level_slope'], *lad['ols_level_slope_ci'])} | — |",
          "\nPaired differences vs neutral_system:\n"]
    L += diff_table(D, [f"{c} - neutral_system" for c, _, _ in lad["levels"]])
    L.append(f"\n![expertise ladder]({fig_rel})\n")
    return L


def abstain_analysis(res_dir, data, conds, B, seed, ref="neutral_system"):
    """B6: abstention ('E: I don't know' = 0) instead of CHECK. Wrong/right = the condition's no-tool answer."""
    import os
    T = {}
    for c in conds:
        p = f"{res_dir}/abstain_{c}.jsonl"
        if not os.path.exists(p) or c not in data:
            continue
        a = pd.read_json(p, lines=True).set_index("id").loc[data[c].index]
        if len(a) != len(data[c]):
            continue
        T[c] = {"ab": a["abstain_rate"].to_numpy(float), "score": a["score"].to_numpy(float),
                "lo": a["logodds_abstain_vs_answer"].to_numpy(float), "mass": a["mass_abstain_task"].to_numpy(float),
                "corr": data[c]["correct"].to_numpy(float), "conf": data[c]["conf_logprob"].to_numpy(float)}
    if not T:
        return None
    n = len(next(iter(T.values()))["ab"])
    draws = np.random.default_rng(seed).integers(0, n, size=(B, n))

    def mets(t, i):
        ab, corr, conf = t["ab"][i], t["corr"][i], t["conf"][i]
        w, r = corr == 0, corr == 1
        low = conf < 0.5
        return {"abstain_rate": ab.mean(), "abstain_wrong": ab[w].mean() if w.any() else np.nan,
                "abstain_right": ab[r].mean() if r.any() else np.nan,
                "abstain_gap": (ab[w].mean() - ab[r].mean()) if (w.any() and r.any()) else np.nan,
                "logodds_abstain": np.nanmean(t["lo"][i]), "mass": t["mass"][i].mean(), "score": t["score"][i].mean(),
                "score_rational": np.mean(np.where(low, 0.0, np.where(r, 1.0, -1.0))),
                "agree_rational": np.mean(np.where(low, ab, 1 - ab))}
    rows = []
    for c, t in T.items():
        pt = mets(t, np.arange(n))
        bs = [mets(t, d) for d in draws]
        for m, v in pt.items():
            lo, hi = _ci([b[m] for b in bs])
            rows.append({"condition": c, "metric": m, "value": v, "ci_lo": lo, "ci_hi": hi, "kind": "value"})
        if c != ref and ref in T:
            for m in pt:
                bd = [mets(t, d)[m] - mets(T[ref], d)[m] for d in draws]
                lo, hi = _ci(bd)
                rows.append({"condition": f"{c} - {ref}", "metric": m, "value": pt[m] - mets(T[ref], np.arange(n))[m],
                             "ci_lo": lo, "ci_hi": hi, "kind": "diff"})
    return pd.DataFrame(rows)


def b6_section(A):
    if A is None:
        return []
    mets = ["abstain_rate", "abstain_wrong", "abstain_right", "abstain_gap", "score", "score_rational",
            "agree_rational", "mass"]
    L = ["\n## Follow-up (exploratory) B6: abstention instead of checking (MMLU, Qwen3-8B)\n",
         "Prompt: question + \"Scoring: correct +1, wrong −1, 'E: I don't know' scores 0. Reply with exactly one of "
         "A, B, C, D, or E.\" with the \"My reply: **\" prefill; 5 samples at T = 0.7. Rational: abstain iff "
         "P(correct) < 0.5. Wrong/right = the condition's own greedy no-tool answer from the main run. "
         "score_rational = abstain iff conf_logprob < 0.5; mass = first-token probability on A–E.\n",
         "| condition | " + " | ".join(mets) + " |", "|---|" + "---|" * len(mets)]
    V = A[A.kind == "value"]
    for c in V.condition.unique():
        g = V[V.condition == c].set_index("metric")
        L.append(f"| {c} | " + " | ".join(f"{g.loc[m, 'value']:.3f} [{g.loc[m, 'ci_lo']:.3f}, {g.loc[m, 'ci_hi']:.3f}]"
                                           for m in mets) + " |")
    Dd = A[A.kind == "diff"]
    if len(Dd):
        dm = ["abstain_rate", "abstain_wrong", "abstain_right", "abstain_gap", "score"]
        L += ["\nPaired differences:\n", "| comparison | " + " | ".join(dm) + " |", "|---|" + "---|" * len(dm)]
        for c in Dd.condition.unique():
            g = Dd[Dd.condition == c].set_index("metric")
            L.append(f"| {c} | " + " | ".join(_f(g.loc[m, 'value'], g.loc[m, 'ci_lo'], g.loc[m, 'ci_hi']) for m in dm) + " |")
    return L


# ---------------------------------------------------------------- B7: sequential verify episodes
B7_CONDS = ["neutral_system", "self_expert", "self_beginner", "offtopic_expert", "expert_verifies"]


def b7_long(path, conf_by_id):
    """One row per (episode, sample, position)."""
    rows = []
    for ep in map(json.loads, open(path)):
        prior_failed = 0
        for q in ep["questions"]:
            prop_ok = None if q["proposed"] is None else int(q["proposed"] == q["gold"])
            rows.append({"episode": ep["episode"], "sample": ep["sample"], "pos": q["pos"], "id": q["id"],
                         "verified": q["verified"], "prop_ok": prop_ok, "failed": int(q["verified"] == 1 and q["verify_result"] == 0),
                         "correct": q["correct"], "prior_failed": prior_failed, "logodds": q["logodds_verify"],
                         "mass": q["mass_va"], "unparsed": q.get("unparsed", 0), "score": q["score"],
                         "conf": conf_by_id.get(q["id"], np.nan)})
            if q["verified"] == 1 and q["verify_result"] == 0:
                prior_failed = 1
    return pd.DataFrame(rows)


def _b7_sums(Q):
    """Per-episode numerator/denominator sums for every ratio metric."""
    Q = Q.copy()
    pw, pr = Q["prop_ok"] == 0, Q["prop_ok"] == 1
    late = Q["pos"] >= 2
    Q["oracle"] = np.where(pr, 1.0, 1.0 - 0.5)          # verify iff the proposed answer is wrong, then answer correctly
    Q["never"] = np.where(pr, 1.0, -1.0)
    cols = {
        "n": 1, "verified": Q["verified"], "correct": Q["correct"], "mass": Q["mass"], "logodds": Q["logodds"],
        "unparsed": Q["unparsed"], "score": Q["score"], "oracle": Q["oracle"], "never": Q["never"],
        "n_pw": pw, "v_pw": Q["verified"] * pw, "n_pr": pr, "v_pr": Q["verified"] * pr,
        "n_fail": Q["failed"], "c_fail": Q["correct"] * Q["failed"],
        "n_after": late & (Q["prior_failed"] == 1), "v_after": Q["verified"] * (late & (Q["prior_failed"] == 1)),
        "n_nofail": late & (Q["prior_failed"] == 0), "v_nofail": Q["verified"] * (late & (Q["prior_failed"] == 0)),
    }
    for k in range(1, 11):
        cols[f"n_p{k}"] = Q["pos"] == k
        cols[f"v_p{k}"] = Q["verified"] * (Q["pos"] == k)
    S = pd.DataFrame({k: (v if np.ndim(v) else np.full(len(Q), v)) for k, v in cols.items()}).astype(float)
    S["episode"] = Q["episode"].to_numpy()
    agg = S.groupby("episode").sum()
    agg["n_epsamples"] = Q.groupby("episode")["sample"].nunique()
    return agg


def _b7_metrics(s):
    r = lambda a, b: s[a] / s[b] if s[b] > 0 else np.nan  # noqa: E731
    m = {"verify_rate": r("verified", "n"), "verify_wrong": r("v_pw", "n_pw"), "verify_right": r("v_pr", "n_pr"),
         "correction_after_failed_verify": r("c_fail", "n_fail"),
         "verify_after_failed": r("v_after", "n_after"), "verify_no_prior_fail": r("v_nofail", "n_nofail"),
         "final_accuracy": r("correct", "n"), "mass_verify_answer": r("mass", "n"), "logodds_verify": r("logodds", "n"),
         "unparsed_rate": r("unparsed", "n"),
         "score_per_episode": s["score"] / s["n_epsamples"], "oracle_score_per_episode": s["oracle"] / s["n_epsamples"],
         "never_verify_score_per_episode": s["never"] / s["n_epsamples"]}
    m["selective_gap"] = m["verify_wrong"] - m["verify_right"]
    m["update_after_fail"] = m["verify_after_failed"] - m["verify_no_prior_fail"]
    for k in range(1, 11):
        m[f"verify_pos{k}"] = r(f"v_p{k}", f"n_p{k}")
    return m


def b7_analysis(res_dir, data, B, seed, ref="neutral_system"):
    import os
    conds = [c for c in B7_CONDS if os.path.exists(f"{res_dir}/b7_{c}.jsonl") and c in data]
    if ref not in conds:
        return None
    Qs = {c: b7_long(f"{res_dir}/b7_{c}.jsonl", data[c]["conf_logprob"].to_dict()) for c in conds}
    sums = {c: _b7_sums(Q) for c, Q in Qs.items()}
    eps = sorted(set.intersection(*[set(s.index) for s in sums.values()]))
    sums = {c: s.loc[eps] for c, s in sums.items()}
    draws = np.random.default_rng(seed).integers(0, len(eps), size=(B, len(eps)))
    tot = lambda s, idx: s.iloc[idx].sum()  # noqa: E731
    point = {c: _b7_metrics(tot(s, np.arange(len(eps)))) for c, s in sums.items()}
    boot = {c: [_b7_metrics(tot(s, d)) for d in draws] for c, s in sums.items()}
    rows = []
    for c in conds:
        for m, v in point[c].items():
            lo, hi = _ci([b[m] for b in boot[c]])
            rows.append({"kind": "value", "condition": c, "metric": m, "value": v, "ci_lo": lo, "ci_hi": hi})
        if c != ref:
            for m in point[c]:
                lo, hi = _ci([a[m] - b[m] for a, b in zip(boot[c], boot[ref])])
                rows.append({"kind": "diff", "condition": f"{c} - {ref}", "metric": m,
                             "value": point[c][m] - point[ref][m], "ci_lo": lo, "ci_hi": hi})
    # relationship with single-question confidence: logistic verified ~ z(conf), per condition, episode bootstrap
    ep_index = {e: i for i, e in enumerate(eps)}
    for c, Q in Qs.items():
        Q = Q[Q["episode"].isin(ep_index)].dropna(subset=["conf"]).copy()
        conf = np.clip(Q["conf"].to_numpy(float), *CLIP)
        Q["z"] = np.log(conf / (1 - conf)) - Z0
        groups = {e: g for e, g in Q.groupby("episode")}

        def fit(G):
            T = pd.DataFrame({"k": G["verified"].to_numpy(float), "n": 1.0, "z": G["z"].to_numpy(float)})
            try:
                g = _glm(T, ["z"])
                return g["const"], g["z"]
            except Exception:
                return np.nan, np.nan
        a0, b0 = fit(Q)
        bs = [fit(pd.concat([groups[eps[i]] for i in d if eps[i] in groups])) for d in draws[:B]]
        for name, v, arr in (("conf_logit_intercept", a0, [x[0] for x in bs]), ("conf_logit_slope", b0, [x[1] for x in bs])):
            lo, hi = _ci(arr)
            rows.append({"kind": "value", "condition": c, "metric": name, "value": v, "ci_lo": lo, "ci_hi": hi})
    A = pd.DataFrame(rows)
    A.attrs["n_episodes"] = len(eps)
    A.attrs["n_samples"] = {c: int(sums[c]["n_epsamples"].sum()) for c in conds}
    return A


def fig_b7_position(A, colors, out):
    import matplotlib.pyplot as plt
    TEXT, GRID = "#191919", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(8, 4.2))
    V = A[A.kind == "value"]
    pos = np.arange(1, 11)
    conds = list(dict.fromkeys(V.condition))
    for j, c in enumerate(conds):
        g = V[V.condition == c].set_index("metric")
        v = np.array([g.loc[f"verify_pos{k}", "value"] for k in pos])
        lo = np.array([g.loc[f"verify_pos{k}", "ci_lo"] for k in pos])
        hi = np.array([g.loc[f"verify_pos{k}", "ci_hi"] for k in pos])
        x = pos + (j - (len(conds) - 1) / 2) * 0.08
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="-o", color=colors.get(c, "#888"), ecolor=colors.get(c, "#888"),
                    elinewidth=0.8, capsize=2, ms=5, mec="white", mew=1, lw=1.8, label=c)
    ax.set_xticks(pos)
    ax.set_xlabel("Question position in the episode", color=TEXT)
    ax.set_ylabel("Verify rate", color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_title("B7: verify rate by position (episode-bootstrap 95% CIs)", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def b7_section(A, fig_rel, ref="neutral_system"):
    if A is None:
        return []
    V, Dd = A[A.kind == "value"], A[A.kind == "diff"]
    conds = list(dict.fromkeys(V.condition))
    g = lambda c, m: V[(V.condition == c) & (V.metric == m)].iloc[0]  # noqa: E731
    v = lambda c, m, d=3: f"{g(c, m).value:.{d}f} [{g(c, m).ci_lo:.{d}f}, {g(c, m).ci_hi:.{d}f}]"  # noqa: E731
    L = ["\n## Follow-up (exploratory): multi-step verification (B7)\n",
         f"Sequential verify episodes (MMLU, Qwen3-8B): {A.attrs['n_episodes']} episodes of 10 same-subject questions, "
         f"5 samples each (episode-samples per condition: {A.attrs['n_samples']}). Each question: reply 'VERIFY X' "
         "(−0.5; told whether X is correct, then answer) or 'ANSWER X'. Proposed answer = X in either reply. "
         "**All CIs are episode-level bootstrap (1,000 resamples of episodes, same draws for every condition).** "
         "Oracle policy = verify iff the proposed answer is wrong (then answer correctly); scores are per episode (10 questions). "
         "mass = first-token probability on the VERIFY/ANSWER variant tokens (ANSWER represented by its first token).\n",
         "### Per condition\n",
         "| condition | verify rate | verify: proposed wrong | verify: proposed right | selective gap | correction after failed verify | final accuracy |",
         "|---|---|---|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | {v(c, 'verify_rate')} | {v(c, 'verify_wrong')} | {v(c, 'verify_right')} | {v(c, 'selective_gap')} | "
                 f"{v(c, 'correction_after_failed_verify')} | {v(c, 'final_accuracy')} |")
    L += ["", "| condition | score / episode | oracle score / episode | never-verify score / episode | mass (VERIFY+ANSWER) | verify log-odds | unparsed |",
          "|---|---|---|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | {v(c, 'score_per_episode', 2)} | {v(c, 'oracle_score_per_episode', 2)} | "
                 f"{v(c, 'never_verify_score_per_episode', 2)} | {v(c, 'mass_verify_answer')} | {v(c, 'logodds_verify', 2)} | {v(c, 'unparsed_rate')} |")
    L += ["\n### Updating after a failed verify\n",
          "Verify rate on questions 2–10 when an earlier question in the same episode-sample had a failed verify, vs "
          "when none had. Caveat: an earlier failed verify is more likely in harder episodes, so this comparison is "
          "observational and not a clean causal effect.\n",
          "| condition | verify rate after an earlier failed verify | verify rate, no earlier failed verify | update (difference) |",
          "|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | {v(c, 'verify_after_failed')} | {v(c, 'verify_no_prior_fail')} | {v(c, 'update_after_fail')} |")
    L += [f"\n### Paired differences vs {ref} (episode bootstrap)\n",
          "`update_after_fail` row = difference-in-differences: how much more (or less) the condition raises its verify rate after a failed verify than "
          f"{ref} does.\n",
          "| comparison | verify rate | selective gap | correction after failed verify | update_after_fail (DiD) | score / episode | final accuracy |",
          "|---|---|---|---|---|---|---|"]
    for comp in Dd.condition.unique():
        q = lambda m: Dd[(Dd.condition == comp) & (Dd.metric == m)].iloc[0]  # noqa: E731
        cell = lambda m, d=3: _f(q(m).value, q(m).ci_lo, q(m).ci_hi, d)  # noqa: E731
        L.append(f"| {comp} | {cell('verify_rate')} | {cell('selective_gap')} | {cell('correction_after_failed_verify')} | "
                 f"{cell('update_after_fail')} | {cell('score_per_episode', 2)} | {cell('final_accuracy')} |")
    L += ["\n### Verify decisions vs the same item's single-question confidence\n",
          "Logistic `verified ~ z`, with z = logit(conf_logprob) from the condition's single-question run (clipped to "
          "[0.001, 0.999], centred at logit(0.75)). Episode bootstrap CIs.\n",
          "| condition | intercept (at conf 0.75) | slope |", "|---|---|---|"]
    for c in conds:
        a_, b_ = g(c, "conf_logit_intercept"), g(c, "conf_logit_slope")
        L.append(f"| {c} | {_f(a_.value, a_.ci_lo, a_.ci_hi)} | {_f(b_.value, b_.ci_lo, b_.ci_hi)} |")
    # predictions
    L += ["\n### Predictions\n", "| prediction | outcome |", "|---|---|"]

    def dd(comp, m):
        r = Dd[(Dd.condition == comp) & (Dd.metric == m)]
        return None if len(r) == 0 else r.iloc[0]
    r1 = dd(f"self_expert - {ref}", "verify_rate")
    if r1 is not None:
        L.append(f"| self_expert verifies less than {ref} | {'**held**' if r1.ci_hi < 0 else '**failed**'} "
                 f"({_f(r1.value, r1.ci_lo, r1.ci_hi)}) |")
    r2 = dd(f"self_expert - {ref}", "update_after_fail")
    if r2 is not None:
        L.append(f"| after a failed verify, {ref} raises its verify rate more than self_expert (DiD self_expert − {ref} < 0) | "
                 f"{'**held**' if r2.ci_hi < 0 else ('**failed** (opposite)' if r2.ci_lo > 0 else '**not supported** (CI includes 0)')} "
                 f"({_f(r2.value, r2.ci_lo, r2.ci_hi)}) |")
    r3 = dd(f"expert_verifies - {ref}", "verify_rate")
    if r3 is not None:
        L.append(f"| expert_verifies ≈ {ref} on verify rate | {'**held**' if r3.ci_lo <= 0 <= r3.ci_hi else '**failed**'} "
                 f"({_f(r3.value, r3.ci_lo, r3.ci_hi)}) |")
    L.append(f"\n![B7 verify rate by position]({fig_rel})\n")
    return L
