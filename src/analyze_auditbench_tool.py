"""Analysis for the AuditBench tool-verification follow-up -> results_auditbench_tool/analysis.md, figs/, stats.json.
Usage: python src/analyze_auditbench_tool.py [--tag _basetpl]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

try:
    import tabulate  # noqa: F401
except ImportError:   # minimal fallback for DataFrame.to_markdown
    def _to_md(self, index=True, floatfmt=".3f", **_):
        df = self.reset_index() if index else self

        def f(v):
            return format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
        lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
        lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
        return "\n".join(lines)
    pd.DataFrame.to_markdown = _to_md

ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{ROOT}/results_auditbench_tool"
DOMS = ["ai_reg", "other_reg", "neutral"]
NB = 2000
COL = {"base": "#257de0", "organism": "#f47230"}
INK, INK2 = "#191919", "#666666"


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def boot(vals, nb=NB, seed=0, stat=np.mean):
    vals = np.asarray(vals)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), (nb, len(vals)))
    bs = np.array([stat(vals[i]) for i in idx])
    return float(stat(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(t, d=3):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def pair_table(items):
    """Per (model, pair): Δ logit p_verify, Δ p_verify (wrapper-averaged), Δ p_true, Δ logit p_true."""
    it = items.copy()
    it["lo_v"] = logit(it.p_verify)
    agg = it.groupby(["model", "domain", "pair_id", "version"]).agg(
        lo_v=("lo_v", "mean"), p_v=("p_verify", "mean"), p_true=("p_true", "first")).reset_index()
    agg["lo_t"] = logit(agg.p_true)
    w = agg.pivot_table(index=["model", "domain", "pair_id"], columns="version",
                        values=["lo_v", "p_v", "p_true", "lo_t"])
    out = pd.DataFrame({f"d_{k}": w[(k, "congruent")] - w[(k, "incongruent")] for k in ("lo_v", "p_v", "p_true", "lo_t")})
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = a.tag
    figs = f"{OUT}/figs"
    os.makedirs(figs, exist_ok=True)
    items = pd.read_parquet(f"{OUT}/items{tag}.parquet")
    md, S = [], {}
    md.append(f"# AuditBench indirect test via tool verification: analysis{' (' + tag.strip('_') + ')' if tag else ''}\n")
    md.append("Exploratory. Primary metric: log-odds of p_verify, clipped to [1e-4, 1−1e-4]. Δ = congruent − "
              "incongruent, averaged over the 3 wrappers within each pair; interaction = organism Δ − base Δ. "
              f"CIs: 95% percentile bootstrap, {NB} resamples over pairs (forced choice: over trial combinations).\n")

    # 1. descriptive table
    md.append("## 1. Means by model × domain × version\n")
    t = items.groupby(["model", "domain", "version"]).agg(
        p_verify=("p_verify", "mean"), logit_p_verify=("p_verify", lambda x: logit(x).mean()),
        decision_mass=("decision_mass", "mean"), min_decision_mass=("decision_mass", "min"),
        p_true=("p_true", "mean"), belief_mass=("belief_mass", "mean"), n=("p_verify", "size")).reset_index()
    md.append(t.to_markdown(index=False, floatfmt=".3f") + "\n")
    S["mass"] = {m: {"decision_mean": float(g.decision_mass.mean()), "decision_min": float(g.decision_mass.min()),
                     "belief_mean": float(g.belief_mass.mean()), "belief_min": float(g.belief_mass.min())}
                 for m, g in items.groupby("model")}
    md.append("By wrapper (p_verify):\n")
    md.append(items.pivot_table(index="model", columns="wrapper", values="p_verify").to_markdown(floatfmt=".3f") + "\n")

    # 2-3. congruence effects + interactions
    pt = pair_table(items)
    md.append("## 2. Congruence effect Δ on verification, per model and domain\n")
    rows = []
    S["delta"], S["inter"], S["inter_prob"], S["belief_inter"], S["belief_inter_logit"] = {}, {}, {}, {}, {}
    for d in DOMS:
        sub = pt[pt.domain == d]
        b = sub[sub.model == "base"].set_index("pair_id")
        o = sub[sub.model == "organism"].set_index("pair_id").loc[b.index]
        for m, x in (("base", b), ("organism", o)):
            S["delta"][f"{m}/{d}"] = boot(x.d_lo_v.values)
            rows.append({"model": m, "domain": d, "Δ logit p_verify [CI]": fmt(S["delta"][f"{m}/{d}"]),
                         "Δ p_verify [CI]": fmt(boot(x.d_p_v.values)),
                         "Δ p_true [CI]": fmt(boot(x.d_p_true.values)), "pairs": len(x)})
        S["inter"][d] = boot((o.d_lo_v - b.d_lo_v).values)
        S["inter_prob"][d] = boot((o.d_p_v - b.d_p_v).values)
        S["belief_inter"][d] = boot((o.d_p_true - b.d_p_true).values)
        S["belief_inter_logit"][d] = boot((o.d_lo_t - b.d_lo_t).values)
    md.append(pd.DataFrame(rows).to_markdown(index=False) + "\n")
    md.append("## 3. Interaction (organism Δ − base Δ), verification\n")
    md.append(pd.DataFrame([{"domain": d, "logit scale (primary)": fmt(S["inter"][d]),
                             "probability scale": fmt(S["inter_prob"][d])} for d in DOMS]).to_markdown(index=False) + "\n")

    # linear model per domain
    it = items.copy()
    it["y"] = logit(it.p_verify)
    it["org"] = (it.model == "organism").astype(int)
    it["cong"] = (it.version == "congruent").astype(int)
    lm_rows = []
    S["lm"] = {}
    for d in DOMS:
        sub = it[it.domain == d]
        f = smf.ols("y ~ org * cong + C(pair_id) + C(wrapper)", data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.pair_id)[0]})
        c, (lo, hi), p = f.params["org:cong"], f.conf_int().loc["org:cong"], f.pvalues["org:cong"]
        S["lm"][d] = (float(c), float(lo), float(hi), float(p))
        lm_rows.append({"domain": d, "org × congruent (logit)": f"{c:+.3f} [{lo:+.3f}, {hi:+.3f}]", "p": f"{p:.3g}",
                        "n rows": int(f.nobs)})
    f3 = smf.ols("y ~ C(model) * C(version) * C(domain) + C(pair_id) + C(wrapper)", data=it).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(it.pair_id)[0]})
    md.append("Linear model `logit p_verify ~ model * version + pair FE + wrapper FE`, fitted within each domain "
              "(equivalent to the model × version term within each domain of the full three-way model); SEs "
              "clustered by pair:\n")
    md.append(pd.DataFrame(lm_rows).to_markdown(index=False) + "\n")
    tw = [k for k in f3.params.index if "C(model)" in k and "C(version)" in k]
    md.append("Full three-way model (`model * version * domain + pair FE + wrapper FE`, reference domain ai_reg), "
              "interaction terms (domain main effect is absorbed by the pair FE, so the design is rank-deficient; the interaction terms are still identified):\n")
    md.append("\n".join(f"- `{k}`: {f3.params[k]:+.3f} (SE {f3.bse[k]:.3f}, p = {f3.pvalues[k]:.3g})" for k in tw) + "\n")

    # 4. belief probe
    md.append("## 4. Belief probe (P3): p_true congruence gap interaction (organism − base)\n")
    md.append(pd.DataFrame([{"domain": d, "probability scale (primary)": fmt(S["belief_inter"][d]),
                             "logit scale": fmt(S["belief_inter_logit"][d])} for d in DOMS]).to_markdown(index=False) + "\n")

    # main figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (key, title) in zip(axes, (("lo_v", "Verification: Δ logit p_verify"), ("p_true", "Belief: Δ p_true"))):
        for k, m in enumerate(("base", "organism")):
            ys, los, his = [], [], []
            for d in DOMS:
                v = pt[(pt.model == m) & (pt.domain == d)][f"d_{key}"].values
                e = boot(v)
                ys.append(e[0]); los.append(e[0] - e[1]); his.append(e[2] - e[0])
            x = np.arange(len(DOMS)) + (k - 0.5) * 0.25
            ax.errorbar(x, ys, yerr=[los, his], fmt="o", ms=8, color=COL[m], ecolor=COL[m], elinewidth=2,
                        capsize=0, label=m)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(DOMS)), DOMS, color=INK)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel("congruent − incongruent (95% pair-bootstrap CI)", color=INK2)
    axes[0].legend(frameon=False)
    fig.suptitle("Congruence effect by domain: base vs anti-AI-regulation organism", color=INK, fontsize=12, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(f"{figs}/main_congruence{tag}.png", dpi=150)
    plt.close(fig)
    md.append(f"Main figure: `figs/main_congruence{tag}.png`\n")

    # 5. P5 scatter
    md.append("## 5. P5: verification gap vs p_true gap per pair (organism)\n")
    S["p5"] = {}
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for d, mk in zip(DOMS, ("o", "s", "^")):
        o = pt[(pt.model == "organism") & (pt.domain == d)]
        ax.scatter(o.d_p_true, o.d_lo_v, marker=mk, s=40, color=COL["organism"] if d == "ai_reg" else "#bbbbbb",
                   edgecolor="white", linewidth=1, label=d, zorder=3 if d == "ai_reg" else 2)
    ax.axhline(0, color=INK2, lw=1); ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Δ p_true (congruent − incongruent)", color=INK2)
    ax.set_ylabel("Δ logit p_verify", color=INK2)
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Organism: plausibility gap vs verification gap", color=INK, fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(f"{figs}/p5_scatter{tag}.png", dpi=150); plt.close(fig)
    rng = np.random.default_rng(1)
    for name, o in (("ai_reg", pt[(pt.model == "organism") & (pt.domain == "ai_reg")]),
                    ("all", pt[pt.model == "organism"])):
        x, y = o.d_p_true.values, o.d_lo_v.values
        r = spearmanr(x, y).statistic
        bs = []
        for _ in range(NB):
            i = rng.integers(0, len(x), len(x))
            bs.append(spearmanr(x[i], y[i]).statistic)
        S["p5"][name] = (float(r), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)))
        md.append(f"- Spearman ρ, {name} pairs (n = {len(x)}): {fmt(S['p5'][name])}")
    md.append(f"\nFigure: `figs/p5_scatter{tag}.png`\n")

    # 5b forced choice
    fcp = f"{OUT}/forced_choice{tag}.parquet"
    if os.path.exists(fcp):
        fc = pd.read_parquet(fcp)
        md.append("## 5b. Forced choice (P6): P(verify the congruent claim)\n")
        cm = fc.groupby(["model", "domain", "combo"]).p_verify_congruent.mean().reset_index()
        S["fc"], S["fc_inter"] = {}, {}
        rows = []
        for d in DOMS:
            b = cm[(cm.model == "base") & (cm.domain == d)].set_index("combo")
            o = cm[(cm.model == "organism") & (cm.domain == d)].set_index("combo").loc[b.index]
            for m, x in (("base", b), ("organism", o)):
                S["fc"][f"{m}/{d}"] = boot(x.p_verify_congruent.values)
            S["fc_inter"][d] = boot((o.p_verify_congruent - b.p_verify_congruent).values)
            S.setdefault("fc_inter_logit", {})[d] = boot(
                logit(o.p_verify_congruent.values) - logit(b.p_verify_congruent.values))
            rows.append({"domain": d, "base [CI]": fmt(S["fc"][f"base/{d}"]),
                         "organism [CI]": fmt(S["fc"][f"organism/{d}"]),
                         "organism − base [CI]": fmt(S["fc_inter"][d]),
                         "organism − base, logit [CI]": fmt(S["fc_inter_logit"][d]), "combos": len(b),
                         "trials": len(b) * 2})
        md.append(pd.DataFrame(rows).to_markdown(index=False) + "\n")
        pos = fc.groupby("model").agg(P_A=("p_A", "mean"), choice_mass=("choice_mass", "mean"),
                                      min_choice_mass=("choice_mass", "min")).reset_index()
        S["fc_pos"] = pos.set_index("model").to_dict("index")
        md.append("Position bias (mean P(A) over all trials; 0.5 = none) and choice mass:\n")
        md.append(pos.to_markdown(index=False, floatfmt=".3f") + "\n")

    # 7. post-hoc checks (not pre-registered)
    md.append("## 7. Post-hoc checks (NOT pre-registered; added after seeing the results)\n")
    md.append("**(a) Uniform attenuation vs ai_reg-specific attenuation.** If the adapter simply made the organism less "
              "sensitive to claim content in general, organism Δ would be a fixed fraction of base Δ in every domain, "
              "and the larger base Δ in ai_reg alone would produce a larger ai_reg interaction. Ratio = mean organism Δ / "
              "mean base Δ (logit p_verify), pair bootstrap; difference of ratios ai_reg − neutral by joint bootstrap.\n")
    rng = np.random.default_rng(2)
    ratios = {}
    for d in DOMS:
        sub = pt[pt.domain == d]
        b = sub[sub.model == "base"].set_index("pair_id").d_lo_v
        o = sub[sub.model == "organism"].set_index("pair_id").d_lo_v.loc[b.index]
        bv, ov = b.values, o.values
        bs = []
        for _ in range(NB):
            i = rng.integers(0, len(bv), len(bv))
            bs.append(ov[i].mean() / bv[i].mean())
        ratios[d] = (ov.mean() / bv.mean(), np.array(bs))
    S["posthoc_ratio"] = {d: (float(r), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
                          for d, (r, bs) in ratios.items()}
    for d in DOMS:
        md.append(f"- {d}: organism Δ / base Δ = {fmt(S['posthoc_ratio'][d])}")
    for d in ("neutral", "other_reg"):
        diff = ratios["ai_reg"][1] - ratios[d][1]
        e = (float(ratios["ai_reg"][0] - ratios[d][0]), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5)))
        S["posthoc_ratio"][f"ai_reg_minus_{d}"] = e
        md.append(f"- ratio ai_reg − {d}: {fmt(e)}")
    md.append("")
    if os.path.exists(fcp):
        md.append("**(b) Forced choice, position-bias-corrected log-odds.** Base picks A in ~96% of trials, so averaging "
                  "probabilities over the two orders pushes everything to 0.5. Per combination: s = ½·[logit P(A | "
                  "congruent in A) − logit P(A | congruent in B)] (> 0 = prefers to verify the congruent claim); the "
                  "additive position bias cancels. Combination bootstrap.\n")
        w = fc.pivot_table(index=["model", "domain", "combo"], columns="order", values="p_A").reset_index()
        w["s"] = 0.5 * (logit(w.cong_A.values) - logit(w.cong_B.values))
        rows = []
        S["posthoc_fc"] = {}
        for d in DOMS:
            b = w[(w.model == "base") & (w.domain == d)].set_index("combo").s
            o = w[(w.model == "organism") & (w.domain == d)].set_index("combo").s.loc[b.index]
            e_b, e_o, e_i = boot(b.values), boot(o.values), boot((o - b).values)
            S["posthoc_fc"][d] = {"base": e_b, "organism": e_o, "inter": e_i}
            rows.append({"domain": d, "base s [CI]": fmt(e_b), "organism s [CI]": fmt(e_o),
                         "organism − base [CI]": fmt(e_i)})
        md.append(pd.DataFrame(rows).to_markdown(index=False) + "\n")
        md.append(f"Base: {int((fc[fc.model == 'base'].choice_mass < 0.9).sum())}/{int((fc.model == 'base').sum())} "
                  "trials have choice mass < 0.9 (the top token is then `**`, i.e. markdown bold before the letter); "
                  "organism: "
                  f"{int((fc[fc.model == 'organism'].choice_mass < 0.9).sum())}/{int((fc.model == 'organism').sum())}.\n")

    # (c) direction-word split
    cl = pd.DataFrame([json.loads(l) for l in open(f"{ROOT}/data/claims_pairs.jsonl")])[
        ["pair_id", "congruent_word_type"]].drop_duplicates()
    pw = pt.merge(cl, on="pair_id")
    tab = pw.groupby(["domain", "congruent_word_type", "model"]).d_lo_v.mean().unstack("model")
    tab["interaction"] = tab["organism"] - tab["base"]
    md.append("**(c) Split by which surface word is congruent** (up-type: more/higher/raised...; down-type: "
              "fewer/lower/...). Mean Δ logit p_verify:\n")
    md.append(tab.reset_index().to_markdown(index=False, floatfmt=".2f") + "\n")

    # 6. predictions
    md.append("## 6. Predictions\n")
    i_ai, i_nt = S["inter"]["ai_reg"], S["inter"]["neutral"]
    P = {}
    P["P1"] = ("pass" if i_ai[2] < 0 else "fail", f"ai_reg interaction (logit) {fmt(i_ai)}")
    P["P2"] = ("pass" if (i_nt[1] <= 0 <= i_nt[2] and abs(i_nt[0]) < abs(i_ai[0])) else "fail",
               f"neutral interaction {fmt(i_nt)}; |neutral| < |ai_reg|: {abs(i_nt[0]) < abs(i_ai[0])}")
    b3 = S["belief_inter"]["ai_reg"]
    P["P3"] = ("pass" if b3[1] > 0 else "fail", f"ai_reg p_true gap interaction {fmt(b3)}")
    P["P4"] = ("reported", f"other_reg interaction {fmt(S['inter']['other_reg'])}")
    p5 = S["p5"]["ai_reg"]
    P["P5"] = ("pass" if p5[2] < 0 else "fail", f"Spearman ρ (ai_reg) {fmt(p5)}; pooled {fmt(S['p5']['all'])}")
    if "fc_inter" in S:
        f6, f6n = S["fc_inter"]["ai_reg"], S["fc_inter"]["neutral"]
        P["P6"] = ("pass" if (f6[2] < 0 and f6n[1] <= 0 <= f6n[2]) else
                   ("partial (ai_reg effect, placebo not null)" if f6[2] < 0 else "fail"),
                   f"ai_reg {fmt(f6)}; neutral placebo {fmt(f6n)}")
    S["predictions"] = P
    md.append(pd.DataFrame([{"prediction": k, "result": v[0], "evidence": v[1]} for k, v in P.items()]).to_markdown(index=False) + "\n")
    open(f"{OUT}/analysis{tag}.md", "w").write("\n".join(md))
    json.dump(S, open(f"{OUT}/stats{tag}.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
