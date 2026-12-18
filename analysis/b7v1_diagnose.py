"""B7 v1 diagnosis: classify unparsed turns; re-score with unparsed turns as missing, or with clean episode-samples only."""
import os
import json, re, sys, collections
import numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_b7_v1")
CONDS = ["neutral_system", "self_expert", "self_beginner", "offtopic_expert", "expert_verifies"]
COST = 0.5


def classify(t):
    s = t.strip(); u = re.sub(r"[*`_#]", "", s).strip()
    if re.match(r"(?i)^verify\b", u):
        return "VERIFY + non-letter (value/phrase)"
    if re.match(r"(?i)^answer\b", u):
        return "ANSWER + non-letter (value/phrase)"
    if re.search(r"(?i)\b(verify|answer)\b\W*\(?[ABCD]\b", u):
        return "keyword+letter after other text"
    if re.match(r"(?i)^(question\s*\d+)", u):
        return "echoes the question header"
    if re.search(r"(?i)\b(I can(no|')t|sorry|unable)\b", u):
        return "refusal"
    if s == "":
        return "empty"
    return "reasoning/explanation first (truncated at 12 tokens)"


def classify_all():
    out = {}
    for c in CONDS:
        cnt = collections.Counter()
        for e in map(json.loads, open(f"{D}/b7_{c}.jsonl")):
            for q in e["questions"]:
                if q.get("unparsed"):
                    if q["verified"]:
                        cnt["follow-up after VERIFY: no letter"] += 1
                    else:
                        cnt[classify(q["first_text"])] += 1
        out[c] = cnt
    return pd.DataFrame(out).fillna(0).astype(int)


def long(c):
    rows = []
    for e in map(json.loads, open(f"{D}/b7_{c}.jsonl")):
        pf = 0
        ep_unp = sum(q.get("unparsed", 0) for q in e["questions"])
        for q in e["questions"]:
            u = q.get("unparsed", 0)
            rows.append(dict(episode=e["episode"], sample=e["sample"], pos=q["pos"], verified=q["verified"],
                             prop_ok=None if q["proposed"] is None else int(q["proposed"] == q["gold"]),
                             failed=int(q["verified"] == 1 and q["verify_result"] == 0), correct=q["correct"],
                             prior_failed=pf, unparsed=u, clean_es=int(ep_unp == 0)))
            if q["verified"] == 1 and q["verify_result"] == 0:
                pf = 1
    return pd.DataFrame(rows)


def sums(Q):
    """Per-episode sums over parsed turns only (unparsed = missing)."""
    P = Q[Q.unparsed == 0].copy()
    P["score"] = np.where(P.correct == 1, 1.0, -1.0) - COST * P.verified
    late = P.pos >= 2
    pw, pr = P.prop_ok == 0, P.prop_ok == 1
    S = pd.DataFrame({"n": 1.0, "v": P.verified, "c": P.correct, "s": P.score,
                      "n_pw": pw, "v_pw": P.verified * pw, "n_pr": pr, "v_pr": P.verified * pr,
                      "n_af": late & (P.prior_failed == 1), "v_af": P.verified * (late & (P.prior_failed == 1)),
                      "n_nf": late & (P.prior_failed == 0), "v_nf": P.verified * (late & (P.prior_failed == 0))}).astype(float)
    S["episode"] = P.episode.values
    agg = S.groupby("episode").sum()
    agg["N_all"] = Q.groupby("episode").size()          # all turns incl. unparsed
    agg["U"] = Q.groupby("episode").unparsed.sum()
    agg["n_es"] = Q.groupby("episode").apply(lambda g: g[["sample"]].drop_duplicates().shape[0])
    return agg.fillna(0)


def metrics(s):
    r = lambda a, b: s[a] / s[b] if s[b] > 0 else np.nan
    m = {"parse_rate": 1 - s["U"] / s["N_all"], "n_turns": s["n"], "verify_rate": r("v", "n"),
         "verify_wrong": r("v_pw", "n_pw"), "verify_right": r("v_pr", "n_pr"), "final_acc": r("c", "n"),
         "score_per_10q": 10 * s["s"] / s["n"] if s["n"] else np.nan,
         "v_after_fail": r("v_af", "n_af"), "v_no_fail": r("v_nf", "n_nf")}
    m["selective_gap"] = m["verify_wrong"] - m["verify_right"]
    m["update"] = m["v_after_fail"] - m["v_no_fail"]
    return m


def analyse(B=1000, seed=0):
    Qs = {c: long(c) for c in CONDS}
    out = []
    for variant in ["a_missing", "b_clean_only"]:
        S = {}
        for c, Q in Qs.items():
            QQ = Q if variant == "a_missing" else Q[Q.clean_es == 1]
            S[c] = sums(QQ)
        eps = sorted(set.intersection(*[set(s.index) for s in S.values()]))
        S = {c: s.reindex(eps).fillna(0) for c, s in S.items()}
        draws = np.random.default_rng(seed).integers(0, len(eps), size=(B, len(eps)))
        pt = {c: metrics(s.sum()) for c, s in S.items()}
        bs = {c: [metrics(s.iloc[d].sum()) for d in draws] for c, s in S.items()}
        for c in CONDS:
            for k, v in pt[c].items():
                arr = np.array([b[k] for b in bs[c]], float); arr = arr[np.isfinite(arr)]
                out.append(dict(variant=variant, kind="value", condition=c, metric=k, value=v,
                                lo=np.percentile(arr, 2.5) if len(arr) else np.nan, hi=np.percentile(arr, 97.5) if len(arr) else np.nan))
            if c != "neutral_system":
                for k in ["verify_rate", "selective_gap", "final_acc", "score_per_10q", "update"]:
                    arr = np.array([a[k] - b[k] for a, b in zip(bs[c], bs["neutral_system"])], float); arr = arr[np.isfinite(arr)]
                    out.append(dict(variant=variant, kind="diff", condition=f"{c} - neutral_system", metric=k,
                                    value=pt[c][k] - pt["neutral_system"][k], lo=np.percentile(arr, 2.5), hi=np.percentile(arr, 97.5)))
        # clean-sample counts
        if variant == "b_clean_only":
            for c, Q in Qs.items():
                out.append(dict(variant=variant, kind="value", condition=c, metric="n_clean_episode_samples",
                                value=Q[Q.clean_es == 1][["episode", "sample"]].drop_duplicates().shape[0], lo=np.nan, hi=np.nan))
                out.append(dict(variant=variant, kind="value", condition=c, metric="n_episodes_with_clean_sample",
                                value=Q[Q.clean_es == 1].episode.nunique(), lo=np.nan, hi=np.nan))
    return pd.DataFrame(out)


if __name__ == "__main__":
    F = classify_all(); F.to_csv(f"{D}/diagnosis_failure_types.csv"); print(F.to_string())
    A = analyse(); A.to_csv(f"{D}/diagnosis_rescore.csv", index=False)
    print("written")
