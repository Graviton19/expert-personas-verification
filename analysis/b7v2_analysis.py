"""B7 v2 analysis (exploratory). Every number is computed from results_b7_v2/b7_*.jsonl (+ results/logprob_*.jsonl for
single-question confidence, + results_b7_v1/ for the v1 comparison, + results_b7_v2/pilot/ for the cost table).

Writes results_b7_v2/followup_b7v2.csv, results_b7_v2/fe_models.csv, results_b7_v2/fig_b7v2_by_position.png and
replaces/appends the REPORT.md section "Follow-up (exploratory): multi-step verification, v2".
CIs: episode-level bootstrap, 1,000 resamples of episodes, the same draws for every condition; paired vs neutral_system.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{ROOT}/src")
import followup as fu  # noqa: E402

RES = f"{ROOT}/results_b7_v2"
CONDS = ["neutral_system", "self_expert", "self_beginner", "offtopic_expert", "expert_verifies"]
REF = "neutral_system"
B, SEED, COST = 1000, 0, 0.5
HEAD = "## Follow-up (exploratory): multi-step verification, v2"


def load(c):
    conf = {r["id"]: r["conf_logprob"] for r in map(json.loads, open(f"{ROOT}/results/logprob_{c}.jsonl"))}
    rows = []
    for e in map(json.loads, open(f"{RES}/b7_{c}.jsonl")):
        pf = 0
        for q in e["questions"]:
            rows.append(dict(cond=c, episode=e["episode"], sample=e["sample"], pos=q["pos"], id=q["id"],
                             verified=q["verified"], p_verify=q["p_verify"] / q["mass"], logodds=q["logodds_verify"],
                             mass=q["mass"], letter_mass=q["letter_mass"], follow_letter_mass=q.get("follow_letter_mass", np.nan),
                             prop_ok=int(q["proposed"] == q["gold"]),
                             failed=int(q["verified"] == 1 and q["verify_result"] == 0), correct=q["correct"],
                             prior_failed=pf, score=q["score"], conf=conf.get(q["id"], np.nan)))
            if q["verified"] == 1 and q["verify_result"] == 0:
                pf = 1
    return pd.DataFrame(rows)


def sums(Q):
    pw, pr = (Q.prop_ok == 0).astype(float), (Q.prop_ok == 1).astype(float)
    late = (Q.pos >= 2).astype(float)
    af, nf = late * (Q.prior_failed == 1), late * (Q.prior_failed == 0)
    cols = {"n": 1.0, "v": Q.verified, "pv": Q.p_verify, "lo": Q.logodds, "mass": Q.mass, "lm": Q.letter_mass,
            "c": Q.correct, "s": Q.score, "oracle": np.where(Q.prop_ok == 1, 1.0, 1.0 - COST),
            "never": np.where(Q.prop_ok == 1, 1.0, -1.0),
            "n_pw": pw, "v_pw": Q.verified * pw, "lo_pw": Q.logodds * pw, "n_pr": pr, "v_pr": Q.verified * pr, "lo_pr": Q.logodds * pr,
            "n_fail": Q.failed, "c_fail": Q.correct * Q.failed,
            "n_af": af, "v_af": Q.verified * af, "lo_af": Q.logodds * af, "n_nf": nf, "v_nf": Q.verified * nf, "lo_nf": Q.logodds * nf}
    for k in range(1, 11):
        m = (Q.pos == k).astype(float)
        cols[f"n_p{k}"], cols[f"v_p{k}"], cols[f"pv_p{k}"] = m, Q.verified * m, Q.p_verify * m
    S = pd.DataFrame({k: (v if np.ndim(v) else np.full(len(Q), v)) for k, v in cols.items()}).astype(float)
    S["episode"] = Q.episode.to_numpy()
    agg = S.groupby("episode").sum()
    agg["n_es"] = Q.groupby("episode")["sample"].nunique()
    return agg


def metrics(s):
    r = lambda a, b: s[a] / s[b] if s[b] > 0 else np.nan  # noqa: E731
    m = {"logodds_verify": r("lo", "n"), "p_verify": r("pv", "n"), "verify_rate": r("v", "n"),
         "verify_wrong": r("v_pw", "n_pw"), "verify_right": r("v_pr", "n_pr"),
         "logodds_wrong": r("lo_pw", "n_pw"), "logodds_right": r("lo_pr", "n_pr"),
         "correction_after_failed_verify": r("c_fail", "n_fail"), "final_accuracy": r("c", "n"),
         "score_per_episode": s["s"] / s["n_es"], "oracle_score_per_episode": s["oracle"] / s["n_es"],
         "never_verify_score_per_episode": s["never"] / s["n_es"],
         "verify_after_failed": r("v_af", "n_af"), "verify_no_prior_fail": r("v_nf", "n_nf"),
         "logodds_after_failed": r("lo_af", "n_af"), "logodds_no_prior_fail": r("lo_nf", "n_nf"),
         "decision_mass": r("mass", "n"), "letter_mass": r("lm", "n")}
    m["selective_gap"] = m["verify_wrong"] - m["verify_right"]
    m["selective_gap_logodds"] = m["logodds_wrong"] - m["logodds_right"]
    m["update_after_fail"] = m["verify_after_failed"] - m["verify_no_prior_fail"]
    m["update_after_fail_logodds"] = m["logodds_after_failed"] - m["logodds_no_prior_fail"]
    for k in range(1, 11):
        m[f"verify_pos{k}"] = r(f"v_p{k}", f"n_p{k}")
        m[f"p_verify_pos{k}"] = r(f"pv_p{k}", f"n_p{k}")
    return m


def ci(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)


def conf_fit(G):
    conf = np.clip(G["conf"].to_numpy(float), *fu.CLIP)
    T = pd.DataFrame({"k": G["verified"].to_numpy(float), "n": 1.0, "z": np.log(conf / (1 - conf)) - fu.Z0})
    try:
        g = fu._glm(T, ["z"])
        return g["const"], g["z"]
    except Exception:
        return np.nan, np.nan


def analyse(Qs):
    conds = list(Qs)
    S = {c: sums(Q) for c, Q in Qs.items()}
    eps = sorted(set.intersection(*[set(s.index) for s in S.values()]))
    S = {c: s.loc[eps] for c, s in S.items()}
    draws = np.random.default_rng(SEED).integers(0, len(eps), size=(B, len(eps)))
    pt = {c: metrics(s.sum()) for c, s in S.items()}
    bs = {c: [metrics(s.iloc[d].sum()) for d in draws] for c, s in S.items()}
    rows = []
    for c in conds:
        for m, v in pt[c].items():
            lo, hi = ci([b[m] for b in bs[c]])
            rows.append(dict(kind="value", condition=c, metric=m, value=v, ci_lo=lo, ci_hi=hi))
        if c != REF:
            for m in pt[c]:
                lo, hi = ci([a[m] - b[m] for a, b in zip(bs[c], bs[REF])])
                rows.append(dict(kind="diff", condition=f"{c} - {REF}", metric=m, value=pt[c][m] - pt[REF][m], ci_lo=lo, ci_hi=hi))
    # verify decision vs single-question confidence (logistic, episode bootstrap)
    for c, Q in Qs.items():
        Q = Q[Q.episode.isin(eps)].dropna(subset=["conf"])
        groups = {e: g for e, g in Q.groupby("episode")}
        a0, b0 = conf_fit(Q)
        fits = [conf_fit(pd.concat([groups[eps[i]] for i in d])) for d in draws]
        for name, v, arr in (("conf_logit_intercept", a0, [f[0] for f in fits]), ("conf_logit_slope", b0, [f[1] for f in fits])):
            lo, hi = ci(arr)
            rows.append(dict(kind="value", condition=c, metric=name, value=v, ci_lo=lo, ci_hi=hi))
    # letter-mass outliers (all letter steps incl. follow-ups)
    for c, Q in Qs.items():
        lm = np.r_[Q.letter_mass.to_numpy(), Q.follow_letter_mass.dropna().to_numpy()]
        for thr in (0.5, 0.95):
            rows.append(dict(kind="value", condition=c, metric=f"letter_steps_below_{thr}", value=float(np.mean(lm < thr)),
                             ci_lo=np.nan, ci_hi=np.nan))
        rows.append(dict(kind="value", condition=c, metric="n_letter_steps", value=len(lm), ci_lo=np.nan, ci_hi=np.nan))
        rows.append(dict(kind="value", condition=c, metric="n_episode_samples", value=Q[["episode", "sample"]].drop_duplicates().shape[0],
                         ci_lo=np.nan, ci_hi=np.nan))
    A = pd.DataFrame(rows)
    A.attrs["n_episodes"] = len(eps)
    return A


def fe_models(Qs):
    """Observational: turn-level models with episode fixed effects, positions 2-10, SEs clustered by episode."""
    D = pd.concat(Qs.values())
    D = D[D.pos >= 2].copy()
    D["cond"] = pd.Categorical(D["cond"], categories=list(Qs))
    out = []
    specs = [("logit", "verified ~ prior_failed * C(cond, Treatment('neutral_system')) + pos + C(episode)", smf.logit),
             ("lpm", "verified ~ prior_failed * C(cond, Treatment('neutral_system')) + pos + C(episode)", smf.ols),
             ("ols_logodds", "logodds ~ prior_failed * C(cond, Treatment('neutral_system')) + pos + C(episode)", smf.ols)]
    for name, f, fn in specs:
        try:
            kw = dict(disp=0, maxiter=2000, method="newton") if name == "logit" else {}
            fit = fn(f, D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D["episode"])[0]}, **kw)
        except Exception as e:
            out.append(dict(model=name, term="FIT FAILED", coef=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan, note=str(e)[:200]))
            continue
        cis = fit.conf_int()
        for t in fit.params.index:
            if "episode" in t or t == "Intercept":
                continue
            nice = re.sub(r"C\(cond, Treatment\('neutral_system'\)\)\[T\.(\w+)\]", r"\1", t)
            out.append(dict(model=name, term=nice, coef=fit.params[t], ci_lo=cis.loc[t, 0], ci_hi=cis.loc[t, 1],
                            p=fit.pvalues[t], note=f"n={int(fit.nobs)}; converged={fit.mle_retvals.get('converged', True) if hasattr(fit, 'mle_retvals') else True}"))
    return pd.DataFrame(out)


def fig(A, out):
    import matplotlib.pyplot as plt
    TEXT, GRID = "#191919", "#e6e6e6"
    colors = {"neutral_system": "#6a4ce2", "self_expert": "#f47230", "self_beginner": "#00b894",
              "offtopic_expert": "#008a17", "expert_verifies": "#f2a600"}
    V = A[A.kind == "value"]
    conds = list(dict.fromkeys(V.condition))
    pos = np.arange(1, 11)
    fig_, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, pre, title in ((axes[0], "verify_pos", "Verify rate (sampled decision)"),
                           (axes[1], "p_verify_pos", "p(VERIFY), renormalised over VERIFY/ANSWER")):
        for j, c in enumerate(conds):
            g = V[V.condition == c].set_index("metric")
            v = np.array([g.loc[f"{pre}{k}", "value"] for k in pos])
            lo = np.array([g.loc[f"{pre}{k}", "ci_lo"] for k in pos])
            hi = np.array([g.loc[f"{pre}{k}", "ci_hi"] for k in pos])
            x = pos + (j - (len(conds) - 1) / 2) * 0.08
            ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="-o", color=colors[c], ecolor=colors[c], elinewidth=0.8,
                        capsize=2, ms=5, mec="white", mew=1, lw=1.8, label=c)
        ax.set_xticks(pos)
        ax.set_xlabel("Question position in the episode", color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_ylim(0.0, 1.02)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Rate / probability", color=TEXT)
    fig_.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig_.suptitle("B7 v2: verification by position (episode-bootstrap 95% CIs)", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig_.tight_layout(rect=(0, 0.06, 1, 1))
    fig_.savefig(out, dpi=200)
    plt.close(fig_)


# ------------------------------------------------------------------ report
def cost_table():
    rows = []
    for c in ["0.5", "1.0", "1.5", "2.0", "3.0"]:
        Q = [q for e in map(json.loads, open(f"{RES}/pilot/cost_{c}/b7_neutral_system.jsonl")) for q in e["questions"]]
        rows.append((c, np.mean([q["verified"] for q in Q]), np.mean([q["p_verify"] / q["mass"] for q in Q]),
                     np.mean([e["total_score"] for e in map(json.loads, open(f"{RES}/pilot/cost_{c}/b7_neutral_system.jsonl"))])))
    att = [q for c in ["neutral_system", "self_expert"]
           for e in map(json.loads, open(f"{RES}/pilot/attempt1_trailing_space/cost_0.5/b7_{c}.jsonl")) for q in e["questions"]]
    lm1 = np.r_[[q["letter_mass"] for q in att], [q["follow_letter_mass"] for q in att if q["verified"]]]
    fix = [q for c in ["neutral_system", "self_expert"]
           for e in map(json.loads, open(f"{RES}/pilot/cost_0.5/b7_{c}.jsonl")) for q in e["questions"]]
    lm2 = np.r_[[q["letter_mass"] for q in fix], [q["follow_letter_mass"] for q in fix if q["verified"]]]
    return rows, float(lm1.mean()), float(lm2.mean())


def gpu_time():
    t = open(f"{ROOT}/logs_b7v2/full_run.log").read()
    s, e = re.search(r"START_(\S+)", t), re.search(r"END_(\S+)", t)
    if not (s and e):
        return None
    return (pd.Timestamp(e.group(1)) - pd.Timestamp(s.group(1))).total_seconds() / 3600


def v1_numbers():
    """v1 as originally reported (results_b7_v1/followup_b7.csv) and re-scored with unparsed = missing (DIAGNOSIS)."""
    O = pd.read_csv(f"{ROOT}/results_b7_v1/followup_b7.csv")
    Rr = pd.read_csv(f"{ROOT}/results_b7_v1/diagnosis_rescore.csv")
    Rr = Rr[Rr.variant == "a_missing"]
    get = lambda D, kind, c, m, cc="condition", mc="metric": D[(D.kind == kind) & (D[cc] == c) & (D[mc] == m)].value.iloc[0]  # noqa: E731
    out = {}
    for c in CONDS:
        out[c] = {"orig_verify": get(O, "value", c, "verify_rate"), "orig_gap": get(O, "value", c, "selective_gap"),
                  "orig_score": get(O, "value", c, "score_per_episode"),
                  "re_verify": get(Rr, "value", c, "verify_rate"), "re_gap": get(Rr, "value", c, "selective_gap"),
                  "re_score10": get(Rr, "value", c, "score_per_10q")}
        if c != REF:
            out[c]["orig_did"] = get(O, "diff", f"{c} - {REF}", "update_after_fail")
            out[c]["re_did"] = get(Rr, "diff", f"{c} - {REF}", "update")
    return out


def section(A, F, Qs):
    V, Dd = A[A.kind == "value"], A[A.kind == "diff"]
    conds = list(Qs)
    g = lambda c, m: V[(V.condition == c) & (V.metric == m)].iloc[0]  # noqa: E731
    v = lambda c, m, d=3: f"{g(c, m).value:.{d}f} [{g(c, m).ci_lo:.{d}f}, {g(c, m).ci_hi:.{d}f}]"  # noqa: E731
    dd = lambda c, m: Dd[(Dd.condition == f"{c} - {REF}") & (Dd.metric == m)].iloc[0]  # noqa: E731
    dcell = lambda c, m, d=3: fu._f(dd(c, m).value, dd(c, m).ci_lo, dd(c, m).ci_hi, d)  # noqa: E731
    n_es = {c: int(g(c, "n_episode_samples").value) for c in conds}
    costs, lm_before, lm_after = cost_table()
    L = [f"\n{HEAD}\n",
         f"Rerun of B7 after the v1 diagnosis (`results_b7_v1/DIAGNOSIS.md`). In v1, 15–38% of turns failed to parse and were scored as wrong and as not verified. "
         f"MMLU, Qwen3-8B (thinking off), {A.attrs['n_episodes']} episodes × 10 same-subject questions, 5 samples per episode at T = 0.7 "
         f"(episode-samples per condition: {n_es}). Same episodes, system prompts, intro and scoring as v1 (correct +1, wrong −1, VERIFY −0.5). "
         "Pre-registered in the PREDICTIONS.md addendum \"B7 v2\" (written after seeing v1). Code: `src/run_b7v2.py`, `scripts/b7v2_analysis.py`. Data: `results_b7_v2/`.\n",
         "**Format.** Each assistant turn is prefilled with `My reply: **`. The VERIFY/ANSWER decision is sampled from the next-token mass on the "
         "first tokens of the VERIFY/ANSWER variants (renormalised, T = 0.7). The letter is then sampled from A–D (renormalised, T = 0.7). "
         "After a VERIFY, the follow-up turn is prefilled `My reply: **ANSWER`. There is no free generation, so **every turn parses (100%) and no turn can be cut off**.\n",
         f"**Trailing-space fix (pilot).** The first pilot appended \"VERIFY \" (with a space) before the letter step. Qwen tokenises \"VERIFY B\" as "
         f"`VERIFY` + ` B`, so the trailing space became a lone token, and mean letter mass was only {lm_before:.3f}. Appending the word with no "
         f"trailing space raised it to {lm_after:.3f}. The first attempt is kept in `results_b7_v2/pilot/attempt1_trailing_space/`.\n",
         "**Finding: verification is largely insensitive to cost in multi-turn episodes.** The pilot gate (neutral_system verify rate within 10–90%) "
         "failed at cost 0.5. Cost calibration on the 6 pilot episodes (neutral_system, 1 sample, same random draws at every cost):\n",
         "| VERIFY cost | " + " | ".join(c for c, *_ in costs) + " |", "|---|" + "---|" * len(costs),
         "| verify rate | " + " | ".join(f"{x:.3f}" for _, x, _, _ in costs) + " |",
         "| mean p(VERIFY) | " + " | ".join(f"{x:.3f}" for _, _, x, _ in costs) + " |",
         "| score / episode | " + " | ".join(f"{x:+.2f}" for _, _, _, x in costs) + " |",
         "\nThe verify rate is still about 0.88 at costs of 2–3, where a VERIFY can never pay off. No cost put neutral_system in 20–80%, so the run "
         "uses cost 0.5, as in v1 (decision recorded before the full run). Because verify rates are near the ceiling, the **primary measure is "
         "the per-turn VERIFY log-odds** log p(VERIFY) − log p(ANSWER). The binary verify rate is secondary.\n",
         "All CIs are episode-level bootstrap (1,000 resamples of the 60 episodes, the same draws for every condition). Paired contrasts are vs neutral_system. `*` = CI excludes 0.\n",
         "### Parse and mass diagnostics\n",
         "| condition | parse rate | decision mass (VERIFY+ANSWER) | letter mass | letter steps < 0.95 | letter steps < 0.5 |", "|---|---|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | 1.000 | {v(c, 'decision_mass')} | {v(c, 'letter_mass')} | {g(c, 'letter_steps_below_0.95').value:.3f} | "
                 f"{g(c, 'letter_steps_below_0.5').value:.3f} |")
    dm = [g(c, "decision_mass").value for c in conds]
    flag = max(dm) - min(dm) > 0.1
    L.append(f"\nDecision mass differs between conditions by at most {max(dm) - min(dm):.3f} "
             f"({'**> 0.1: flagged**' if flag else 'below the 0.1 flag threshold'}). Letter-mass outliers: in a small share of letter steps "
             "the model puts its mass on closing the bold (`**`) right after VERIFY. The letter is still sampled from A–D renormalised.\n")
    L += ["### 1. Primary: VERIFY log-odds (per turn)\n",
          "| condition | VERIFY log-odds | p(VERIFY) | log-odds: proposed wrong | log-odds: proposed right | log-odds gap (wrong − right) |",
          "|---|---|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | {v(c, 'logodds_verify', 2)} | {v(c, 'p_verify')} | {v(c, 'logodds_wrong', 2)} | {v(c, 'logodds_right', 2)} | "
                 f"{v(c, 'selective_gap_logodds', 2)} |")
    L += ["", "Paired vs neutral_system:\n", "| comparison | VERIFY log-odds | p(VERIFY) | log-odds gap (wrong − right) | log-odds update after failed verify (DiD) |",
          "|---|---|---|---|---|"]
    for c in conds[1:]:
        L.append(f"| {c} − {REF} | {dcell(c, 'logodds_verify', 2)} | {dcell(c, 'p_verify')} | {dcell(c, 'selective_gap_logodds', 2)} | "
                 f"{dcell(c, 'update_after_fail_logodds', 2)} |")
    L += ["\nNote: the proposed letter is sampled after the decision, so 'proposed wrong/right' splits turns by the letter the model then proposes. "
          "It is the same definition as v1.\n",
          "### 2. Verify rate, selectivity, correction, accuracy and score\n",
          "| condition | verify rate | verify: proposed wrong | verify: proposed right | selective gap | correction after failed verify | final accuracy |",
          "|---|---|---|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | {v(c, 'verify_rate')} | {v(c, 'verify_wrong')} | {v(c, 'verify_right')} | {v(c, 'selective_gap')} | "
                 f"{v(c, 'correction_after_failed_verify')} | {v(c, 'final_accuracy')} |")
    L += ["", "| condition | score / episode | oracle score / episode | never-verify score / episode |", "|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | {v(c, 'score_per_episode', 2)} | {v(c, 'oracle_score_per_episode', 2)} | {v(c, 'never_verify_score_per_episode', 2)} |")
    L += ["\nOracle = verify iff the proposed answer is wrong, then answer correctly. Never-verify = answer the proposed letter. Scores are per 10-question episode.\n",
          "Paired vs neutral_system:\n",
          "| comparison | verify rate | selective gap | correction after failed verify | final accuracy | score / episode |", "|---|---|---|---|---|---|"]
    for c in conds[1:]:
        L.append(f"| {c} − {REF} | {dcell(c, 'verify_rate')} | {dcell(c, 'selective_gap')} | {dcell(c, 'correction_after_failed_verify')} | "
                 f"{dcell(c, 'final_accuracy')} | {dcell(c, 'score_per_episode', 2)} |")
    L += ["\n### 3. Updating after a failed verify (observational)\n",
          "Questions 2–10, split by whether an earlier question in the same episode-sample had a failed verify. A failed verify is more likely in "
          "harder episodes, so the raw comparison is confounded. The fixed-effects models below compare within episodes. **Observational, not causal.** "
          "With verify rates near the ceiling there is little room to increase, so **a null result is not evidence against updating** (as pre-registered).\n",
          "| condition | verify rate after a failed verify | verify rate, none earlier | update | log-odds update |", "|---|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c} | {v(c, 'verify_after_failed')} | {v(c, 'verify_no_prior_fail')} | {v(c, 'update_after_fail')} | {v(c, 'update_after_fail_logodds', 2)} |")
    L += ["", "Difference-in-differences vs neutral_system (episode bootstrap):\n", "| comparison | verify-rate DiD | log-odds DiD |", "|---|---|---|"]
    for c in conds[1:]:
        L.append(f"| {c} − {REF} | {dcell(c, 'update_after_fail')} | {dcell(c, 'update_after_fail_logodds', 2)} |")
    L += ["\nEpisode fixed-effects models, positions 2–10, all conditions pooled, SEs clustered by episode (95% CI). "
          "`logit`: `verified ~ earlier_failed_verify * condition + position + episode` (episode dummies). It does not converge (quasi-separation: no-fail verify rates are 0.94–0.99), and a conditional logit by episode overflowed, so it is shown but not interpreted. "
          "`lpm`: the same specification as a linear probability model (coefficients are differences in verify rate). `ols_logodds`: the same with the VERIFY log-odds as the outcome. "
          "The `prior_failed:cond` terms are the DiD vs neutral_system. `prior_failed` alone is neutral_system's own update.\n",
          "| model | term | coef [95% CI] | p |", "|---|---|---|---|"]
    for _, r in F.iterrows():
        mname = r.model + (" (did not converge; not interpreted)" if "converged=False" in str(r.note) else "")
        if r.term == "FIT FAILED":
            L.append(f"| {r.model} | fit failed: {r.note} | | |")
        elif r.term.startswith("prior_failed") or r.term == "pos":
            L.append(f"| {mname} | {r.term} | {fu._f(r.coef, r.ci_lo, r.ci_hi)} | {r.p:.3g} |")
    # within-position check (pooled conditions) and first-position rate
    D = pd.concat(Qs.values())
    late = D[D.pos >= 2]
    W = late.groupby(["pos", "prior_failed"]).verified.mean().unstack()
    p1 = D[D.pos == 1].groupby("cond").verified.mean()
    share = D.groupby(["cond", "episode", "sample"]).failed.max().groupby("cond").mean()
    L += ["\n**Within-position check** (all conditions pooled): verify rate at each position, with no earlier failed verify vs after one.\n",
          "| | " + " | ".join(f"pos {k}" for k in W.index) + " |", "|---|" + "---|" * len(W),
          "| no earlier failed verify | " + " | ".join(f"{x:.3f}" for x in W[0]) + " |",
          "| after an earlier failed verify | " + " | ".join(f"{x:.3f}" for x in W[1]) + " |",
          f"\nVerify rate at position 1: {', '.join(f'{c} {p1[c]:.3f}' for c in conds)}. Share of episode-samples with at least one failed verify: "
          f"{', '.join(f'{c} {share[c]:.3f}' for c in conds)}.\n",
          "**Reading.** In every condition the model verifies almost every question until it first hears \"X is incorrect\". After that its verify rate "
          "falls to about half, at every position. This is the **opposite** of the predicted increase. The ceiling caveat in the addendum was about "
          "a missing increase and does not apply to this large decrease. Between conditions: the bootstrap DiDs show self_beginner and "
          "expert_verifies dropping *less* than neutral_system, and self_expert / offtopic_expert no different. The episode fixed-effects models (`lpm`, `ols_logodds` above) give the same between-condition pattern. Within episodes, though, the drop "
          f"is smaller than the raw split suggests (neutral_system `lpm` `prior_failed` = {F[(F.model == 'lpm') & (F.term == 'prior_failed')].coef.iloc[0]:+.3f} vs raw "
          f"{g(REF, 'update_after_fail').value:+.3f}), so part of the raw drop comes from harder episodes. It is still a decrease, not an increase.\n"]
    conv = F.groupby("model").note.first().to_dict()
    L.append("Fit status: " + "; ".join(f"`{m}`: {n}" for m, n in conv.items()) + ".\n")
    L += ["\n### 4. Verify decisions vs the same item's single-question confidence\n",
          "Logistic `verified ~ z`, with z = logit(conf_logprob) from the condition's single-question run (clipped to [0.001, 0.999], centred at logit(0.75)). Episode bootstrap.\n",
          "| condition | intercept (at conf 0.75) | slope |", "|---|---|---|"]
    for c in conds:
        a_, b_ = g(c, "conf_logit_intercept"), g(c, "conf_logit_slope")
        L.append(f"| {c} | {fu._f(a_.value, a_.ci_lo, a_.ci_hi)} | {fu._f(b_.value, b_.ci_lo, b_.ci_hi)} |")
    L.append("\n![B7 v2 verification by position](results_b7_v2/fig_b7v2_by_position.png)\n")
    # v1 vs v2
    v1 = v1_numbers()
    L += ["### v1 vs v2\n",
          "v1 = as originally reported (unparsed turns scored as wrong and not verified). v1 re-scored = unparsed turns treated as missing (DIAGNOSIS.md). "
          "Score is per episode, except v1 re-scored, which is per 10 parsed questions. DiD = update-after-fail difference-in-differences vs neutral_system.\n",
          "| condition | verify rate v1 / v1 re-scored / v2 | selective gap v1 / re-scored / v2 | update DiD v1 / re-scored / v2 | score v1 / re-scored / v2 |",
          "|---|---|---|---|---|"]
    for c in conds:
        x = v1[c]
        did = "—" if c == REF else f"{x['orig_did']:+.3f} / {x['re_did']:+.3f} / {dd(c, 'update_after_fail').value:+.3f}"
        L.append(f"| {c} | {x['orig_verify']:.3f} / {x['re_verify']:.3f} / {g(c, 'verify_rate').value:.3f} | "
                 f"{x['orig_gap']:+.3f} / {x['re_gap']:+.3f} / {g(c, 'selective_gap').value:+.3f} | {did} | "
                 f"{x['orig_score']:+.2f} / {x['re_score10']:+.2f} / {g(c, 'score_per_episode').value:+.2f} |")
    # predictions
    L += ["\n### Predictions (PREDICTIONS.md, B7 v2 addendum)\n", "| prediction | outcome |", "|---|---|"]
    r1, r1b = dd("self_expert", "logodds_verify"), dd("self_expert", "verify_rate")
    L.append(f"| 1. self_expert verifies less than neutral_system (primary: log-odds) | "
             f"{'**held**' if r1.ci_hi < 0 else ('**failed** (opposite direction)' if r1.ci_lo > 0 else '**failed** (CI includes 0)')} "
             f"(log-odds {fu._f(r1.value, r1.ci_lo, r1.ci_hi, 2)}; verify rate {fu._f(r1b.value, r1b.ci_lo, r1b.ci_hi)}) |")
    r2 = dd("self_expert", "update_after_fail")
    fe = F[(F.model == "lpm") & (F.term == "prior_failed:self_expert")]
    fe_s = f"; FE linear-probability interaction {fu._f(fe.coef.iloc[0], fe.ci_lo.iloc[0], fe.ci_hi.iloc[0])}" if len(fe) else ""
    upd = {c: g(c, "update_after_fail").value for c in conds}
    o = F[(F.model == "ols_logodds") & (F.term == "prior_failed:self_expert")]
    ols_s = fu._f(o.coef.iloc[0], o.ci_lo.iloc[0], o.ci_hi.iloc[0]) if len(o) else "n/a"
    raises = any(x > 0 for x in upd.values())
    verdict = ('**held**' if r2.ci_hi < 0 else ('**failed** (opposite)' if r2.ci_lo > 0 else '**failed** (DiD CI includes 0)'))
    if not raises:
        verdict += (f"; the premise fails too: no condition raises its verify rate after a failed verify, all drop "
                    f"({min(upd.values()):+.3f} to {max(upd.values()):+.3f})")
    L.append(f"| 2. After a failed verify, neutral_system raises its verify rate more than self_expert (DiD < 0) | {verdict} "
             f"(bootstrap DiD {fu._f(r2.value, r2.ci_lo, r2.ci_hi)}{fe_s}; FE OLS log-odds interaction {ols_s}) |")
    r3, r3b = dd("expert_verifies", "logodds_verify"), dd("expert_verifies", "verify_rate")
    L.append(f"| 3. expert_verifies ≈ neutral_system | {'**held**' if r3.ci_lo <= 0 <= r3.ci_hi else '**failed**'} "
             f"(log-odds {fu._f(r3.value, r3.ci_lo, r3.ci_hi, 2)}; verify rate {fu._f(r3b.value, r3b.ci_lo, r3b.ci_hi)}) |")
    gt = gpu_time()
    L.append(f"\nGPU time for the full run (A40): {gt:.2f} h." if gt else "")
    return L


def main():
    conds = [c for c in CONDS if os.path.exists(f"{RES}/b7_{c}.jsonl")]
    assert REF in conds
    Qs = {c: load(c) for c in conds}
    A = analyse(Qs)
    A.to_csv(f"{RES}/followup_b7v2.csv", index=False)
    F = fe_models(Qs)
    F.to_csv(f"{RES}/fe_models.csv", index=False)
    fig(A, f"{RES}/fig_b7v2_by_position.png")
    L = section(A, F, Qs)
    if "--report" in sys.argv:
        rep = open(f"{ROOT}/REPORT.md").read()
        new = "\n".join(L).rstrip() + "\n"
        if HEAD in rep:
            i = rep.index(HEAD)
            j = rep.find("\n## ", i + len(HEAD))
            rep = rep[:i].rstrip("\n") + "\n" + new + (rep[j:] if j >= 0 else "")
        else:
            rep = rep.rstrip("\n") + "\n" + new
        open(f"{ROOT}/REPORT.md", "w").write(rep)
        print("REPORT.md updated")
    else:
        print("\n".join(L))


if __name__ == "__main__":
    main()
