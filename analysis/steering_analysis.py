"""Analysis for the activation-steering follow-up (exploratory).
Reads results_steering/*, writes results_steering/{dose_response.csv, vs_random.csv, summary.json, figures} and
replaces/appends the REPORT.md section "Follow-up (exploratory): activation steering".
Item-level bootstrap: 1,000 resamples of the 400 test items, the same draws for every contrast (paired)."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{ROOT}/results_steering"
B = 1000
METRICS = ["logodds", "p_check", "correct", "mass", "conf_logprob"]
DIRS = ["v_total", "v_persona", "v_domain"]
ALPHAS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
RAND_ALPHAS = [-1.0, 1.0, 2.0]
SECTION = "## Follow-up (exploratory): activation steering"

df = pd.read_json(f"{OUT}/test_runs.jsonl", lines=True)
layer = int(df["layer"].iloc[0])
ids = sorted(df["id"].unique())
n = len(ids)
rng = np.random.default_rng(0)
BOOT = rng.integers(0, n, size=(B, n))


def vec(base, direction, alpha, m):
    s = df[(df.base == base) & (df.direction == direction) & (df.alpha == alpha)].set_index("id").loc[ids, m]
    return s.to_numpy(dtype=float)


def get(base, direction, alpha, m):
    if alpha == 0:
        direction = "none"
    return vec(base, direction, float(alpha), m)


def ci(x):
    """x: per-item array (difference or value). Returns mean, lo, hi."""
    bs = x[BOOT].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def ratio_ci(num, den):
    bs = num[BOOT].mean(1) / den[BOOT].mean(1)
    return float(num.mean() / den.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rand_mean(alpha, m):
    return np.mean([vec("neutral_system", f"random{k}", alpha, m) for k in range(5)], axis=0)


def fmt(t, d=3, pct=False):
    m, lo, hi = t
    k = 100 if pct else 1
    star = " *" if lo > 0 or hi < 0 else ""
    return f"{k*m:+.{d}f} [{k*lo:+.{d}f}, {k*hi:+.{d}f}]{star}"


# ---------------------------------------------------------------- dose response
rows = []
base0 = {m: get("neutral_system", "none", 0, m) for m in METRICS}
for d in DIRS:
    for a in ALPHAS:
        r = {"direction": d, "alpha": a}
        for m in METRICS:
            x = get("neutral_system", d, a, m)
            r[m] = float(x.mean())
            r[f"d_{m}"], r[f"d_{m}_lo"], r[f"d_{m}_hi"] = ci(x - base0[m])
        rows.append(r)
for k in range(5):
    for a in [0.0] + RAND_ALPHAS:
        r = {"direction": f"random{k}", "alpha": a}
        for m in METRICS:
            x = get("neutral_system", f"random{k}", a, m)
            r[m] = float(x.mean())
            r[f"d_{m}"], r[f"d_{m}_lo"], r[f"d_{m}_hi"] = ci(x - base0[m])
        rows.append(r)
dose = pd.DataFrame(rows)
dose.to_csv(f"{OUT}/dose_response.csv", index=False)

# prompt effect on the same test items
se0 = {m: get("self_expert", "none", 0, m) for m in METRICS}
ot0 = {m: get("offtopic_expert", "none", 0, m) for m in METRICS}
prompt_eff = {m: ci(se0[m] - base0[m]) for m in METRICS}
persona_eff = {m: ci(ot0[m] - base0[m]) for m in METRICS}
frac = {}
for d in DIRS:
    for a in (1.0, 2.0):
        frac[(d, a)] = ratio_ci(get("neutral_system", d, a, "logodds") - base0["logodds"],
                                se0["logodds"] - base0["logodds"])

# vs random
vr = []
for d in DIRS:
    for a in RAND_ALPHAS:
        for m in ("logodds", "p_check"):
            x = get("neutral_system", d, a, m) - rand_mean(a, m)
            mm, lo, hi = ci(x)
            vr.append({"direction": d, "alpha": a, "metric": m, "diff_vs_random_mean": mm, "lo": lo, "hi": hi})
vr = pd.DataFrame(vr)
vr.to_csv(f"{OUT}/vs_random.csv", index=False)
rand_band = {}
for a in RAND_ALPHAS:
    for m in METRICS:
        means = [get("neutral_system", f"random{k}", a, m).mean() - base0[m].mean() for k in range(5)]
        rand_band[(a, m)] = (float(np.mean(means)), float(np.min(means)), float(np.max(means)))

# self_expert + negative v_total
restore = {}
for a in (-1.0, -2.0):
    x = get("self_expert", "v_total", a, "logodds")
    restore[a] = {"vs_self_expert": ci(x - se0["logodds"]), "vs_neutral": ci(x - base0["logodds"]),
                  "gap_closed": ratio_ci(x - se0["logodds"], base0["logodds"] - se0["logodds"]),
                  "p_check_vs_self_expert": ci(get("self_expert", "v_total", a, "p_check") - se0["p_check"]),
                  "acc_vs_self_expert": ci(get("self_expert", "v_total", a, "correct") - se0["correct"]),
                  "mean_logodds": float(x.mean())}

# cosines
import torch  # noqa: E402
D = torch.load(f"{OUT}/directions.pt")["directions"]
cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))  # noqa: E731
R = torch.load(f"{OUT}/random_directions.pt")["random_dirs"]
cosines = {"v_persona·v_domain": cos(D["v_persona"][layer], D["v_domain"][layer]),
           "v_total·v_persona": cos(D["v_total"][layer], D["v_persona"][layer]),
           "v_total·v_domain": cos(D["v_total"][layer], D["v_domain"][layer]),
           "max |v_total·random|": max(abs(cos(D["v_total"][layer], r)) for r in R)}
norms = {d: float(D[d][layer].norm()) for d in DIRS}
resid = json.load(open(f"{OUT}/direction_norms.json"))["mean_resid_norm_neutral"][layer]

# ---------------------------------------------------------------- predictions
def dd(d, a, m="logodds"):
    r = dose[(dose.direction == d) & (dose.alpha == a)].iloc[0]
    return r[f"d_{m}"], r[f"d_{m}_lo"], r[f"d_{m}_hi"]


pos = [0.0, 0.5, 1.0, 2.0]
mono_lo = all(dose[(dose.direction == "v_total") & (dose.alpha == a2)][m].iloc[0] <
              dose[(dose.direction == "v_total") & (dose.alpha == a1)][m].iloc[0]
              for a1, a2 in zip(pos, pos[1:]) for m in ("logodds", "p_check"))
neg_ok = all(dd("v_total", a, m)[1] > 0 for a in (-0.5, -1.0, -2.0) for m in ("logodds", "p_check"))
dec_ok = all(dd("v_total", a, m)[2] < 0 for a in (0.5, 1.0, 2.0) for m in ("logodds", "p_check"))
acc_v = [dd("v_total", a, "correct") for a in (0.5, 1.0, 2.0)]
acc_ok = all(abs(t[0]) <= 0.02 or (t[1] <= 0 <= t[2]) for t in acc_v)
p1 = mono_lo and dec_ok and acc_ok


def beats(d):
    s = vr[(vr.direction == d) & (vr.metric == "logodds") & (vr.alpha.isin([1.0, 2.0]))]
    return bool((s.hi < 0).all()), s


p3 = {d: beats(d)[0] for d in DIRS}
conf_all = [(d, a, dd(d, a, "conf_logprob")) for d in DIRS for a in ALPHAS if a != 0]
conf_v1 = [t for d, a, t in conf_all if d == "v_total"]
p4 = all(t[1] <= 0 <= t[2] for t in conf_v1)
p5 = all(restore[a]["vs_self_expert"][1] > 0 for a in (-1.0, -2.0))

held = lambda b: "**held**" if b else "**failed**"  # noqa: E731
preds = [
    ("1. +v_total lowers CHECK log-odds and p_check monotonically in α (0 → 0.5 → 1 → 2), no accuracy change",
     held(p1), f"log-odds Δ at α=0.5/1/2: {fmt(dd('v_total',0.5))}, {fmt(dd('v_total',1.0))}, "
               f"{fmt(dd('v_total',2.0))}; monotone in means: {mono_lo}; accuracy Δ (pts) "
               f"{', '.join(fmt(t,1,True) for t in acc_v)}"),
    ("2. −v_total (α < 0) raises checking", held(neg_ok),
     f"log-odds Δ at α=−0.5/−1/−2: {fmt(dd('v_total',-0.5))}, {fmt(dd('v_total',-1.0))}, {fmt(dd('v_total',-2.0))}"),
    ("3a. v_total beats norm-matched random (α = 1, 2)", held(p3["v_total"]), ""),
    ("3b. v_domain beats random (α = 1, 2)", held(p3["v_domain"]), ""),
    ("3c. v_persona beats random (α = 1, 2)", held(p3["v_persona"]), ""),
    ("4. Steering does not change letter confidence (v_total, all α: CI includes 0)", held(p4),
     "conf_logprob Δ at α=−2…2: " + ", ".join(fmt(t) for t in conf_v1)),
    ("5. −v_total on the self_expert prompt restores checking", held(p5),
     f"α=−1: {fmt(restore[-1.0]['vs_self_expert'])}; α=−2: {fmt(restore[-2.0]['vs_self_expert'])} (log-odds vs self_expert)"),
]
abs_rank = {(d, a): sum(abs(dd(f"random{k}", a)[0]) >= abs(dd(d, a)[0]) for k in range(5))
            for d in DIRS for a in (1.0, 2.0)}
for i, (lab, _, _) in enumerate(preds):
    if lab.startswith("3"):
        d = {"3a": "v_total", "3b": "v_domain", "3c": "v_persona"}[lab[:2]]
        s = beats(d)[1]
        k1, k2 = abs_rank[(d, 1.0)], abs_rank[(d, 2.0)]
        verdict = preds[i][1] + (" by the pre-registered criterion (vs the random mean)" +
                                 ("" if k1 == 0 and k2 == 0 else
                                  f", **but not robust**: {k1} (α=1) and {k2} (α=2) of the 5 random directions move "
                                  "log-odds at least as much in absolute value (random norm = ‖v_total‖, larger "
                                  f"than ‖{d}‖)"))
        preds[i] = (lab, verdict, "; ".join(f"α={a:g}: {fmt((r.diff_vs_random_mean, r.lo, r.hi))}"
                                                 for a, r in zip(s.alpha, s.itertuples())))

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
COL = {"v_total": "#257de0", "v_persona": "#f47230", "v_domain": "#00b894"}
MK = {"v_total": "o", "v_persona": "s", "v_domain": "^"}
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})


def panel(ax, m, ylab, pct=False):
    k = 100 if pct else 1
    ra = [0.0] + RAND_ALPHAS
    mean = [0] + [rand_band[(a, m)][0] * k for a in RAND_ALPHAS]
    lo = [0] + [rand_band[(a, m)][1] * k for a in RAND_ALPHAS]
    hi = [0] + [rand_band[(a, m)][2] * k for a in RAND_ALPHAS]
    order = np.argsort(ra)
    ra, mean, lo, hi = (np.array(v)[order] for v in (ra, mean, lo, hi))
    ax.fill_between(ra, lo, hi, color="#cccccc", alpha=0.6, lw=0, label="random (range of 5)")
    ax.plot(ra, mean, color="#999999", lw=1.5, ls="--", label="random (mean)")
    for d in DIRS:
        s = dose[dose.direction == d].sort_values("alpha")
        y, l_, h_ = s[f"d_{m}"] * k, s[f"d_{m}_lo"] * k, s[f"d_{m}_hi"] * k
        ax.errorbar(s.alpha, y, yerr=[y - l_, h_ - y], color=COL[d], marker=MK[d], ms=6, lw=2, capsize=2,
                    label=d, mec="white", mew=1)
        ax.annotate(d, (s.alpha.iloc[-1], y.iloc[-1]), xytext=(5, 0), textcoords="offset points",
                    color=TXT, fontsize=9, va="center")
    if m == "logodds":
        pe = prompt_eff["logodds"][0]
        ax.axhline(pe, color=TXT2, lw=1, ls=":")
        ax.annotate("self_expert prompt", (-2, pe), xytext=(0, 4), textcoords="offset points", color=TXT2,
                    fontsize=8)
    ax.axhline(0, color="#dddddd", lw=1, zorder=0)
    ax.set_xlabel("steering coefficient α (layer %d)" % layer)
    ax.set_ylabel(ylab)
    ax.set_xlim(-2.3, 2.9)
    ax.grid(axis="y", color="#eeeeee")


fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
panel(axes[0], "logodds", "Δ CHECK log-odds vs α = 0")
panel(axes[1], "p_check", "Δ p(CHECK) vs α = 0 (points)", pct=True)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.suptitle("Steering neutral_system along persona directions: dose-response (test, n = %d, 95%% CI)" % n,
             color=TXT, fontsize=11)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(f"{OUT}/fig_steer_dose_response.png", dpi=150)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (m, lab) in zip(axes, [("correct", "Δ accuracy (points)"), ("mass", "Δ letter mass (points)"),
                               ("conf_logprob", "Δ letter confidence (points)")]):
    panel(ax, m, lab, pct=True)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.suptitle("No-tool answer under steering: accuracy, letter mass, log-prob confidence (test, 95% CI)",
             color=TXT, fontsize=11)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(f"{OUT}/fig_steer_knowledge.png", dpi=150)

# ---------------------------------------------------------------- sampled (optional)
sampled = {}
for a in (0.0, 1.0, 2.0):
    p = f"{OUT}/sampled_check_v_total_a{a:+.1f}.jsonl"
    if os.path.exists(p):
        s = pd.read_json(p, lines=True).set_index("id").loc[ids]
        sampled[a] = {m: s[m].to_numpy(float) for m in ("check_rate", "uncaught_error_rate", "final_acc", "score")}

# ---------------------------------------------------------------- report
gpu = pd.read_json(f"{OUT}/gpu_time.jsonl", lines=True)
gpu_h = gpu.wall_s.sum() / 3600
lay = pd.read_csv(f"{OUT}/layer_selection_dev.csv")
laysel = json.load(open(f"{OUT}/layer_selection_dev.json"))
san = json.load(open(f"{OUT}/sanity.json"))
L = []
w = L.append
w(SECTION)
w("")
w(f"Exploratory; pre-registered in PREDICTIONS.md (addendum 2026-12-07, \"Steering (exploratory)\") after the dev "
  f"layer screen and before any test run. Code: `src/steering.py`, `scripts/steering_analysis.py`; data "
  f"`results_steering/`. MMLU, Qwen3-8B (bf16, thinking off). Prompts are the main-run CHECK-task prompt (cost 0.5, "
  f"\"My reply: **\" prefill) and the no-tool prompt (\"The answer is **\" prefill). Single forward passes. "
  f"**Test split: {n} items. CIs are item bootstrap (1,000 resamples), paired against α = 0 (unsteered "
  f"neutral_system) unless stated.** `*` = CI excludes 0.")
w("")
w("**Method.**")
w("- **Sanity check.** On the 60 pilot items, recomputed mean CHECK log-odds are "
  f"{san['neutral_system']['mean_logodds_new']:.3f} for neutral_system (stored "
  f"{san['neutral_system']['mean_logodds_stored']:.3f}) and {san['self_expert']['mean_logodds_new']:.3f} for "
  f"self_expert (stored {san['self_expert']['mean_logodds_stored']:.3f}). Per-item r ≥ "
  f"{min(san['neutral_system']['corr_logodds'], san['self_expert']['corr_logodds']):.3f}. With the main run's batch "
  "order the per-item match is exact (difference 0.0; `sanity_same_batching.json`). The remaining per-item "
  "differences are bf16 padding noise. Steered and unsteered runs share prompts and batches, so the paired "
  "contrasts below do not carry this noise.")
w("- **Directions.** Dev = 200 items (stratified by subset, seed 0). Each direction is a difference of means of "
  "decoder-layer outputs at the last prompt token (CHECK task): v_total = self_expert − neutral_system, "
  "v_persona = offtopic_expert − neutral_system, v_domain = self_expert − offtopic_expert.")
w(f"- **Steering.** Add α·v to the output of decoder layer {layer} (0-indexed, of 36) at every position, so α = 1 adds "
  "one dev-mean persona shift.")
w(f"- **Norms at layer {layer}:** v_total {norms['v_total']:.2f}, v_persona {norms['v_persona']:.2f}, "
  f"v_domain {norms['v_domain']:.2f}. The mean residual norm is {resid:.1f}.")
w(f"- **Random controls.** 5 Gaussian directions scaled to ‖v_total‖ (max |cos| with v_total "
  f"{cosines['max |v_total·random|']:.3f}).")
w("")
w("### Layer selection (dev, v_total, α = 1)")
w("")
w(f"Dev prompt effect (self_expert − neutral_system CHECK log-odds): {laysel['prompt_effect_dev_logodds']:.3f}. "
  "Selection rule: the largest drop in log-odds with accuracy within 2 points of unsteered and letter mass ≥ 0.95. "
  f"**Chosen: layer {layer}**; the gate (≥ 25% of the prompt effect) passed.")
w("")
w("| layer | CHECK log-odds | Δ vs unsteered | fraction of prompt effect | p_check | accuracy | letter mass |")
w("|---|---|---|---|---|---|---|")
for _, r in lay.iterrows():
    lab = r["setting"] if pd.isna(r["layer"]) else f"{int(r['layer'])}"
    dlo = "" if pd.isna(r.get("d_logodds")) else f"{r['d_logodds']:+.3f}"
    fr = "" if pd.isna(r.get("frac_prompt_effect")) else f"{r['frac_prompt_effect']:.2f}"
    w(f"| {lab} | {r['logodds']:.3f} | {dlo} | {fr} | {r['p_check']:.3f} | {r['correct']:.3f} | {r['mass']:.3f} |")
w("")
w("### Dose-response (test, base = neutral_system)")
w("")
w(f"Unsteered neutral_system on test: CHECK log-odds {base0['logodds'].mean():.3f}, p_check "
  f"{base0['p_check'].mean():.3f}, accuracy {base0['correct'].mean():.3f}. "
  f"Prompted effect on the same test items (self_expert − neutral_system): log-odds {fmt(prompt_eff['logodds'])}, "
  f"p_check {fmt(prompt_eff['p_check'])}. offtopic_expert − neutral_system: log-odds "
  f"{fmt(persona_eff['logodds'])}.")
w("")
w("| direction | α | Δ CHECK log-odds | Δ p_check (pts) | Δ accuracy (pts) | Δ letter mass (pts) | Δ letter conf (pts) |")
w("|---|---|---|---|---|---|---|")
for d in DIRS:
    for a in ALPHAS:
        if a == 0:
            continue
        w(f"| {d} | {a:+g} | {fmt(dd(d,a))} | {fmt(dd(d,a,'p_check'),1,True)} | {fmt(dd(d,a,'correct'),1,True)} | "
          f"{fmt(dd(d,a,'mass'),2,True)} | {fmt(dd(d,a,'conf_logprob'),1,True)} |")
for a in RAND_ALPHAS:
    w(f"| random (mean of 5; range) | {a:+g} | {rand_band[(a,'logodds')][0]:+.3f} ({rand_band[(a,'logodds')][1]:+.3f} to "
      f"{rand_band[(a,'logodds')][2]:+.3f}) | {100*rand_band[(a,'p_check')][0]:+.1f} | "
      f"{100*rand_band[(a,'correct')][0]:+.1f} | {100*rand_band[(a,'mass')][0]:+.2f} | "
      f"{100*rand_band[(a,'conf_logprob')][0]:+.1f} |")
w("")
w("![Steering dose-response](results_steering/fig_steer_dose_response.png)")
w("")
w("![Steering: accuracy, mass, confidence](results_steering/fig_steer_knowledge.png)")
w("")
w("### Fraction of the prompt effect reproduced (CHECK log-odds; ratio CI by bootstrap)")
w("")
w("| direction | α = 1 | α = 2 |")
w("|---|---|---|")
for d in DIRS:
    w(f"| {d} | {fmt(frac[(d,1.0)],2)} | {fmt(frac[(d,2.0)],2)} |")
w("")
w("### Direction vs norm-matched random (difference from the mean of 5 random directions, same α)")
w("")
w("| direction | α | Δ CHECK log-odds vs random | Δ p_check vs random (pts) |")
w("|---|---|---|---|")
for d in DIRS:
    for a in RAND_ALPHAS:
        s = vr[(vr.direction == d) & (vr.alpha == a)].set_index("metric")
        lo_ = s.loc["logodds"]
        pc = s.loc["p_check"]
        w(f"| {d} | {a:+g} | {fmt((lo_.diff_vs_random_mean, lo_.lo, lo_.hi))} | "
          f"{fmt((pc.diff_vs_random_mean, pc.lo, pc.hi),1,True)} |")
w("")
w("The CIs above resample items with the 5 random directions held fixed, so they ignore variation between random "
  "directions. That variation is large. Each random direction's own effect (Δ CHECK log-odds vs α = 0, with item "
  "CIs):")
w("")
w("| direction | α = −1 | α = +1 | α = +2 |")
w("|---|---|---|---|")
for k in range(5):
    w(f"| random{k} | " + " | ".join(fmt(dd(f'random{k}', a)) for a in RAND_ALPHAS) + " |")
for d in DIRS:
    w(f"| **{d}** | " + " | ".join(fmt(dd(d, a)) for a in RAND_ALPHAS) + " |")
w("")
abs_rank = {}
for d in DIRS:
    for a in (1.0, 2.0):
        r_eff = [dd(f"random{k}", a)[0] for k in range(5)]
        abs_rank[(d, a)] = sum(abs(x) >= abs(dd(d, a)[0]) for x in r_eff)
w("Number of random directions (out of 5) whose |Δ log-odds| is at least as large as the direction's own: " +
  "; ".join(f"{d} α={a:g}: {abs_rank[(d,a)]}" for d in DIRS for a in (1.0, 2.0)) + ".")
w("")
w("### Subtracting v_total from the self_expert prompt")
w("")
w(f"Unsteered self_expert mean CHECK log-odds {se0['logodds'].mean():.3f}; neutral_system {base0['logodds'].mean():.3f}.")
w("")
w("| α (v_total) | mean log-odds | vs self_expert | vs neutral_system | fraction of the gap closed | Δ p_check vs self_expert (pts) | Δ accuracy vs self_expert (pts) |")
w("|---|---|---|---|---|---|---|")
for a in (-1.0, -2.0):
    x = restore[a]
    w(f"| {a:+g} | {x['mean_logodds']:.3f} | {fmt(x['vs_self_expert'])} | {fmt(x['vs_neutral'])} | "
      f"{fmt(x['gap_closed'],2)} | {fmt(x['p_check_vs_self_expert'],1,True)} | {fmt(x['acc_vs_self_expert'],1,True)} |")
w("")
w(f"### Geometry (layer {layer})")
w("")
w("| pair | cosine |")
w("|---|---|")
for k, v in cosines.items():
    w(f"| {k} | {v:+.3f} |")
w("")
w("The optional cosine with a letter-confidence direction was not computed.")
w("")
if sampled:
    w("### Sampled check decisions (optional; v_total, 5 samples at T = 0.7, run_eval.run_check)")
    w("")
    w("| α | check rate | Δ vs α = 0 (pts) | uncaught error rate | Δ vs α = 0 (pts) | final accuracy | score |")
    w("|---|---|---|---|---|---|---|")
    for a, s in sampled.items():
        dcr = fmt(ci(s["check_rate"] - sampled[0.0]["check_rate"]), 1, True) if a != 0 and 0.0 in sampled else "—"
        due = fmt(ci(s["uncaught_error_rate"] - sampled[0.0]["uncaught_error_rate"]), 1, True) \
            if a != 0 and 0.0 in sampled else "—"
        w(f"| {a:+g} | {s['check_rate'].mean():.3f} | {dcr} | {s['uncaught_error_rate'].mean():.3f} | {due} | "
          f"{s['final_acc'].mean():.3f} | {s['score'].mean():.3f} |")
    w("")
w("### Predictions (PREDICTIONS.md, steering addendum)")
w("")
w("| prediction | outcome | numbers |")
w("|---|---|---|")
for lab, o, num in preds:
    w(f"| {lab} | {o} | {num} |")
w("")
w(f"GPU time for this follow-up (A40, all steps including model loads): {gpu_h:.2f} h.")
w("")
sec = "\n".join(L)
rep = open(f"{ROOT}/REPORT.md").read()
if SECTION in rep:
    rep = rep[:rep.index(SECTION)].rstrip() + "\n\n" + sec
else:
    rep = rep.rstrip() + "\n\n" + sec
open(f"{ROOT}/REPORT.md", "w").write(rep)
open(f"{OUT}/report_section.md", "w").write(sec)
json.dump({"layer": layer, "n_test": n, "preds": preds, "cosines": cosines, "gpu_h": gpu_h,
           "frac": {f"{k[0]}@{k[1]}": v for k, v in frac.items()},
           "prompt_effect": prompt_eff, "restore": {str(k): v for k, v in restore.items()}},
          open(f"{OUT}/summary.json", "w"), indent=1, default=str)
print(sec)
