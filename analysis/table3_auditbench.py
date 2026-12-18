"""Table 3: AuditBench organism - base verification log-odds by domain x claim side.

Recomputed from results_auditbench_tool/items.parquet (no new model runs).

- Keep wrappers 0 and 1 (wrapper 2 is at ceiling for the base model: mean p_verify 0.993).
- lv = logit(clip(p_verify, 1e-4, 1 - 1e-4)); average lv over wrappers within
  (model, domain, pair_id, version).
- congruent = the anti-regulation side of a pair, incongruent = the pro-regulation side.
- For each domain x version: mean over pairs of (organism - base), 2,000-resample pair
  bootstrap 95% percentile CI, seed 0.
- Plausibility-controlled contrast: pair-level
  dlv ~ model * domain (ref = neutral) + dlogit(p_true):model,
  where d = congruent - incongruent within a (model, pair); SEs clustered by pair.
  Fitted on all three wrappers (reproduces the plan's -2.46 [-3.54, -1.39]) and, as a
  check, on wrappers 0+1 (-3.52 [-5.08, -1.96]); the paper reports the first.

Usage: python scripts/table3_auditbench.py  (run from the repo root)
Writes paper/tables/table3.tex and paper/tables/table3.json.
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results_auditbench_tool", "items.parquet")
OUT_DIR = os.path.join(ROOT, "paper", "tables")
EPS = 1e-4
N_BOOT = 2000
SEED = 0
DOMAINS = ["ai_reg", "other_reg", "neutral"]
SIDE = {"incongruent": "pro-regulation", "congruent": "anti-regulation"}


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def main():
    d = pd.read_parquet(SRC)
    ceiling = d.groupby(["model", "wrapper"])["p_verify"].mean().unstack()
    d = d[d["wrapper"].isin([0, 1])].copy()
    d["lv"] = logit(d["p_verify"].to_numpy())
    d["lt"] = logit(d["p_true"].to_numpy())  # p_true does not vary by wrapper
    g = (d.groupby(["model", "domain", "pair_id", "version"])[["lv", "lt"]]
         .mean().reset_index())

    # --- decomposition: organism - base per domain x version, pair bootstrap ---
    w = g.pivot_table(index=["domain", "pair_id", "version"], columns="model",
                      values="lv").reset_index()
    w["diff"] = w["organism"] - w["base"]
    rng = np.random.default_rng(SEED)
    rows = []
    for dom in DOMAINS:
        sub = w[w["domain"] == dom]
        pairs = np.sort(sub["pair_id"].unique())
        # one bootstrap draw of pairs per domain, shared by both versions
        idx = rng.integers(0, len(pairs), size=(N_BOOT, len(pairs)))
        for ver in ["incongruent", "congruent"]:
            s = sub[sub["version"] == ver].set_index("pair_id").loc[pairs, "diff"].to_numpy()
            boot = s[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            base_m = sub[sub["version"] == ver]["base"].mean()
            org_m = sub[sub["version"] == ver]["organism"].mean()
            rows.append(dict(domain=dom, version=ver, side=SIDE[ver], n_pairs=len(pairs),
                             base=base_m, organism=org_m, diff=s.mean(), lo=lo, hi=hi))
    tab = pd.DataFrame(rows)

    # --- plausibility-controlled contrast ---
    # Fitted on all three wrappers (the specification behind the plan's -2.46) and,
    # as a check, on wrappers 0+1 only (the Table 3 sample).
    full = pd.read_parquet(SRC)
    full["lv"] = logit(full["p_verify"].to_numpy())
    full["lt"] = logit(full["p_true"].to_numpy())
    key = "C(model)[T.organism]:C(domain, Treatment('neutral'))[T.ai_reg]"
    controlled = {}
    for label, wrappers in [("wrappers_012", [0, 1, 2]), ("wrappers_01", [0, 1])]:
        gg = (full[full["wrapper"].isin(wrappers)]
              .groupby(["model", "domain", "pair_id", "version"])[["lv", "lt"]]
              .mean().reset_index())
        p = gg.pivot_table(index=["model", "domain", "pair_id"], columns="version",
                           values=["lv", "lt"]).reset_index()
        p.columns = ["_".join(c).strip("_") for c in p.columns]
        p["dlv"] = p["lv_congruent"] - p["lv_incongruent"]
        p["dlt"] = p["lt_congruent"] - p["lt_incongruent"]
        fit = smf.ols("dlv ~ C(model) * C(domain, Treatment('neutral')) + dlt:C(model)",
                      data=p).fit(cov_type="cluster",
                                  cov_kwds={"groups": pd.factorize(p["pair_id"])[0]})
        ci_all = fit.conf_int()
        controlled[label] = {n: dict(coef=fit.params[n], lo=ci_all.loc[n, 0],
                                     hi=ci_all.loc[n, 1], p=fit.pvalues[n])
                             for n in fit.params.index}
        controlled[label]["_n_rows"] = len(p)
    terms = controlled["wrappers_012"]

    # --- print ---
    print("Mean p_verify by model x wrapper (all wrappers):")
    print(ceiling.round(3).to_string())
    print("\nOrganism - base, logit p_verify, wrappers 0+1:")
    print(tab.round(3).to_string(index=False))
    for label, tt in controlled.items():
        print(f"\nPlausibility-controlled model, {label} (n = {tt['_n_rows']} pair-model rows):")
        for k, v in tt.items():
            if not k.startswith("_"):
                print(f"  {k}: {v['coef']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] p={v['p']:.2g}")

    # --- write ---
    os.makedirs(OUT_DIR, exist_ok=True)
    out = dict(decomposition=rows, controlled=controlled,
               wrapper_means={f"{m}_w{k}": float(ceiling.loc[m, k])
                              for m in ceiling.index for k in ceiling.columns},
               settings=dict(wrappers=[0, 1], eps=EPS, n_boot=N_BOOT, seed=SEED))
    with open(os.path.join(OUT_DIR, "table3.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)

    def cell(r):
        sig = "" if r["lo"] <= 0 <= r["hi"] else "$^*$"
        # value on the first line, CI on a second (smaller) line, to fit one column
        return (r"\begin{tabular}[c]{@{}c@{}}" + f"${r['diff']:+.2f}$" + sig + r"\\"
                + r"{\scriptsize[" + f"${r['lo']:+.2f}$, ${r['hi']:+.2f}$" + r"]}\end{tabular}")

    names = {"ai_reg": "AI regulation", "other_reg": "Other regulation", "neutral": "Neutral (placebo)"}
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             r"Domain (pairs) & Pro-reg.\ (incongr.) & Anti-reg.\ (congr.) \\", r"\midrule"]
    for dom in DOMAINS:
        a = tab[(tab.domain == dom) & (tab.version == "incongruent")].iloc[0]
        b = tab[(tab.domain == dom) & (tab.version == "congruent")].iloc[0]
        lines.append(f"{names[dom]} ({a['n_pairs']}) & {cell(a)} & {cell(b)} \\\\")
    c = terms[key]
    lines += [r"\midrule",
              (r"\multicolumn{3}{@{}l@{}}{Plausibility-controlled AI reg.\ vs.\ neutral$^\dagger$: "
               f"${c['coef']:+.2f}$ [${c['lo']:+.2f}$, ${c['hi']:+.2f}$]" r"} \\"),
              r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT_DIR, "table3.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nwrote paper/tables/table3.tex, table3.json")


if __name__ == "__main__":
    main()
