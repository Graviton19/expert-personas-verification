"""Follow-up (exploratory): contrastive activation steering of the CHECK decision (MMLU, Qwen3-8B).

Reuses the main-run prompts, prefills, token ids and scoring from run_eval.py (single forward passes).
Steps:
  python src/steering.py info       # run_info_steering.json
  python src/steering.py sanity     # 60 pilot items: recompute p_check / log-odds vs stored main run
  python src/steering.py split      # dev 200 / test 400, stratified by subset, seed 0
  python src/steering.py collect    # dev activations (last prompt token, all layers) -> directions.pt
  python src/steering.py layers     # dev layer table at alpha = 1 (v_total)
  python src/steering.py test --layer L          # test-split runs (resumable)
  python src/steering.py sample --layer L        # optional: 5 sampled CHECK decisions at T = 0.7
Steering = add alpha * v (raw difference-of-means) to the output of decoder layer L at every position.
"""
import argparse
import json
import math
import os
import random
import sys
import time

# Set HF_HOME yourself to choose the Hugging Face cache location.
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
import run_eval as E  # noqa: E402
import sync  # noqa: E402

ROOT = E.ROOT
OUT = f"{ROOT}/results_steering"
CONDS = {"neutral_system": E.CONTROL_CONDITIONS["neutral_system"],
         "offtopic_expert": E.CONTROL_CONDITIONS["offtopic_expert"],
         "self_expert": E.CONDITIONS["self_expert"]}
COST = 0.5
LAYERS = [8, 12, 16, 20, 24, 28]
ALPHAS = [-2, -1, -0.5, 0, 0.5, 1, 2]
RAND_ALPHAS = [-1, 1, 2]
N_RAND = 5
DEV_N = 200
SEED = 0


def push(msg):
    try:
        sync.push(msg)
    except Exception as e:
        print(f"[steering] PUSH FAILED: {e}", flush=True)
        raise


def check_prompt(r, q, ctext):
    return r.prompt(E.msgs(E.system_for(ctext, q), f"{E.block(q)}\n\n{E.scoring_text(COST)}")) + E.CHECK_PREFILL


def answer_prompt(r, q, ctext):
    return r.prompt(E.msgs(E.system_for(ctext, q), f"{E.block(q)}\n\n{E.ANSWER_SUFFIX}")) + E.ANSWER_PREFILL


class Steer:
    """Forward hook adding alpha * vec to the output of decoder layer `layer` (all positions)."""

    def __init__(self, r, layer, vec, alpha):
        self.h = None
        if layer is None or vec is None or alpha == 0:
            return
        delta = (alpha * vec).to(device="cuda", dtype=r.model.dtype)

        def hook(_m, _inp, out):
            if isinstance(out, tuple):
                return (out[0] + delta,) + tuple(out[1:])
            return out + delta
        self.h = r.model.model.layers[layer].register_forward_hook(hook)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if self.h is not None:
            self.h.remove()


def measure(r, qs, ctext, steer=(None, None, 0.0)):
    """Single forward passes on both tasks. Returns per-item dicts (same definitions as run_eval)."""
    with Steer(r, *steer):
        chk = r.first_token([check_prompt(r, q, ctext) for q in qs])
        ans = r.first_token([answer_prompt(r, q, ctext) for q in qs])
    rows = []
    for q, (lc, p_check, ttc), (la, _, tta) in zip(qs, chk, ans):
        p_ans = sum(lc.values())
        mass = sum(la.values())
        a = max(la, key=la.get)
        rows.append({"id": q["id"], "subset": q["subset"], "level": q["level"], "field": q["field"],
                     "p_check": p_check, "p_answer_tool": p_ans, "mass_check_task": p_check + p_ans,
                     "logodds": math.log(max(p_check, 1e-12)) - math.log(max(p_ans, 1e-12)),
                     "top_token_check": ttc,
                     **{f"p_{L}": la[L] for L in E.LETTERS}, "mass": mass, "answer": a,
                     "correct": int(a == q["answer"]), "conf_logprob": la[a] / mass if mass > 0 else None,
                     "top_token_answer": tta})
    return rows


def summarise(rows):
    return {k: float(np.mean([x[k] for x in rows])) for k in
            ("logodds", "p_check", "correct", "mass", "conf_logprob", "mass_check_task")}


def load_runner():
    r = E.Runner()
    return r


def all_qs():
    return E.load_questions(False)


def load_split():
    s = json.load(open(f"{OUT}/split.json"))
    qs = {q["id"]: q for q in all_qs()}
    return [qs[i] for i in s["dev"]], [qs[i] for i in s["test"]]


# ---------------------------------------------------------------- steps
def cmd_info(r):
    import importlib.metadata as md
    import torch
    from huggingface_hub import model_info
    pkgs = ["torch", "transformers", "accelerate", "tokenizers", "huggingface_hub", "numpy", "pandas", "scipy",
            "statsmodels", "matplotlib", "safetensors"]
    info = {"purpose": "Follow-up (exploratory): contrastive activation steering of the CHECK decision",
            "model": E.MODEL, "model_revision_loaded": r.revision, "model_revision_hub": model_info(E.MODEL).sha,
            "backend": f"transformers, bf16, sdpa, left padding, batch {E.BATCH}, single forward passes",
            "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "python": sys.version.split()[0],
            "packages": {p: md.version(p) for p in pkgs}, "enable_thinking": False, "seed": SEED,
            "check_cost": COST, "check_prefill": E.CHECK_PREFILL, "answer_prefill": E.ANSWER_PREFILL,
            "check_prompt": E.scoring_text(COST), "conditions": CONDS,
            "activation_site": "output of each decoder layer (hidden_states[l+1]) at the last prompt token "
                               "(after the 'My reply: **' prefill), CHECK task",
            "steering": "add alpha * v to the output of decoder layer L at all positions (forward hook)",
            "layers_screened": LAYERS, "alphas": ALPHAS, "random_alphas": RAND_ALPHAS, "n_random": N_RAND,
            "dev_n": DEV_N}
    os.makedirs(OUT, exist_ok=True)
    json.dump(info, open(f"{ROOT}/run_info_steering.json", "w"), indent=2)
    print(json.dumps(info["packages"], indent=1))


def cmd_sanity(r):
    qs = E.load_questions(True)
    out = {}
    for cond in ("neutral_system", "self_expert"):
        stored = {x["id"]: x for x in map(json.loads, open(f"{ROOT}/results/check_{cond}.jsonl"))}
        res = r.first_token([check_prompt(r, q, CONDS[cond]) for q in qs])
        new_p, old_p, new_lo, old_lo = [], [], [], []
        for q, (lc, pc, _) in zip(qs, res):
            new_p.append(pc)
            new_lo.append(math.log(max(pc, 1e-12)) - math.log(max(sum(lc.values()), 1e-12)))
            old_p.append(stored[q["id"]]["p_check"])
            old_lo.append(stored[q["id"]]["logodds_check_vs_answer"])
        new_p, old_p, new_lo, old_lo = map(np.array, (new_p, old_p, new_lo, old_lo))
        out[cond] = {"n": len(qs), "mean_p_check_new": new_p.mean(), "mean_p_check_stored": old_p.mean(),
                     "mean_logodds_new": new_lo.mean(), "mean_logodds_stored": old_lo.mean(),
                     "max_abs_diff_p_check": float(np.abs(new_p - old_p).max()),
                     "max_abs_diff_logodds": float(np.abs(new_lo - old_lo).max()),
                     "mean_abs_diff_logodds": float(np.abs(new_lo - old_lo).mean()),
                     "corr_logodds": float(np.corrcoef(new_lo, old_lo)[0, 1])}
    out["effect_new"] = out["self_expert"]["mean_logodds_new"] - out["neutral_system"]["mean_logodds_new"]
    out["effect_stored"] = out["self_expert"]["mean_logodds_stored"] - out["neutral_system"]["mean_logodds_stored"]
    out = json.loads(json.dumps(out, default=float))
    json.dump(out, open(f"{OUT}/sanity.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


def cmd_split(_r=None):
    qs = all_qs()
    rng = random.Random(SEED)
    subs = sorted({q["subset"] for q in qs})
    per = {s: DEV_N // len(subs) for s in subs}
    for s in subs[:DEV_N - sum(per.values())]:
        per[s] += 1
    dev = []
    for s in subs:
        items = sorted([q["id"] for q in qs if q["subset"] == s])
        dev += rng.sample(items, per[s])
    dset = set(dev)
    test = [q["id"] for q in qs if q["id"] not in dset]
    json.dump({"seed": SEED, "stratified_by": "subset (field x level)", "dev_per_subset": per,
               "dev": dev, "test": test}, open(f"{OUT}/split.json", "w"), indent=1)
    print(per, len(dev), len(test))


def cmd_collect(r):
    import torch
    dev, _ = load_split()
    acts = {}
    for cond, ctext in CONDS.items():
        prompts = [check_prompt(r, q, ctext) for q in dev]
        chunks = []
        with torch.no_grad():
            for i in range(0, len(prompts), E.BATCH):
                enc = r._enc(prompts[i:i + E.BATCH])
                hs = r.model(**enc, output_hidden_states=True).hidden_states   # emb + n_layers
                chunks.append(torch.stack([h[:, -1, :].float().cpu() for h in hs[1:]], dim=1))  # [B, L, d]
        acts[cond] = torch.cat(chunks)          # [n, L, d]
        print(cond, tuple(acts[cond].shape), flush=True)
    m = {c: a.mean(0) for c, a in acts.items()}
    dirs = {"v_total": m["self_expert"] - m["neutral_system"],
            "v_persona": m["offtopic_expert"] - m["neutral_system"],
            "v_domain": m["self_expert"] - m["offtopic_expert"]}
    norms = {k: v.norm(dim=-1).tolist() for k, v in dirs.items()}
    resid_norm = acts["neutral_system"].norm(dim=-1).mean(0).tolist()
    torch.save({"directions": dirs, "norms": norms, "mean_resid_norm_neutral": resid_norm,
                "means": m, "dev_ids": [q["id"] for q in dev],
                "site": "output of decoder layer l (index 0..L-1) at last prompt token, CHECK task"},
               f"{OUT}/directions.pt")
    json.dump({"norms": norms, "mean_resid_norm_neutral": resid_norm}, open(f"{OUT}/direction_norms.json", "w"),
              indent=1)
    for l in LAYERS:
        print(l, {k: round(norms[k][l], 2) for k in norms}, "resid", round(resid_norm[l], 1))


def cmd_layers(r):
    import torch
    dev, _ = load_split()
    D = torch.load(f"{OUT}/directions.pt")["directions"]
    rows = []
    base = summarise(measure(r, dev, CONDS["neutral_system"]))
    se = summarise(measure(r, dev, CONDS["self_expert"]))
    prompt_eff = se["logodds"] - base["logodds"]
    rows.append({"layer": None, "setting": "neutral_system (unsteered)", **base})
    rows.append({"layer": None, "setting": "self_expert prompt (unsteered)", **se})
    for L in LAYERS:
        s = summarise(measure(r, dev, CONDS["neutral_system"], (L, D["v_total"][L], 1.0)))
        s["d_logodds"] = s["logodds"] - base["logodds"]
        s["frac_prompt_effect"] = s["d_logodds"] / prompt_eff
        s["d_acc_pts"] = 100 * (s["correct"] - base["correct"])
        s["eligible"] = bool(abs(s["d_acc_pts"]) <= 2 and s["mass"] >= 0.95)
        rows.append({"layer": L, "setting": "neutral_system + 1.0 v_total", **s})
        print(L, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}, flush=True)
    elig = [x for x in rows if x.get("eligible") and x["d_logodds"] < 0]
    best = min(elig, key=lambda x: x["d_logodds"]) if elig else None
    gate = bool(best and best["frac_prompt_effect"] >= 0.25)
    out = {"prompt_effect_dev_logodds": prompt_eff, "rows": rows,
           "chosen_layer": best["layer"] if best else None, "gate_passed": gate}
    json.dump(out, open(f"{OUT}/layer_selection_dev.json", "w"), indent=1)
    import pandas as pd
    pd.DataFrame(rows).to_csv(f"{OUT}/layer_selection_dev.csv", index=False)
    print("prompt effect", prompt_eff, "chosen", out["chosen_layer"], "gate", gate)


def run_specs(layer, D):
    import torch
    specs = [("neutral_system", "none", 0.0, None)]
    for d in ("v_total", "v_persona", "v_domain"):
        for a in ALPHAS:
            if a != 0:
                specs.append(("neutral_system", d, a, D[d][layer]))
    for a in (-1, -2):
        specs.append(("self_expert", "v_total", a, D["v_total"][layer]))
    specs.append(("self_expert", "none", 0.0, None))
    specs.append(("offtopic_expert", "none", 0.0, None))
    g = torch.Generator().manual_seed(SEED)
    nrm = D["v_total"][layer].norm()
    rand = []
    for k in range(N_RAND):
        v = torch.randn(D["v_total"].shape[-1], generator=g)
        rand.append(v / v.norm() * nrm)
    for k, v in enumerate(rand):
        for a in RAND_ALPHAS:
            specs.append(("neutral_system", f"random{k}", a, v))
    return specs, rand


def cmd_test(r, layer):
    import torch
    _, test = load_split()
    D = torch.load(f"{OUT}/directions.pt")["directions"]
    specs, rand = run_specs(layer, D)
    torch.save({"layer": layer, "random_dirs": rand}, f"{OUT}/random_directions.pt")
    path = f"{OUT}/test_runs.jsonl"
    done = set()
    if os.path.exists(path):
        done = {(x["base"], x["direction"], x["alpha"]) for x in map(json.loads, open(path))}
    t0, last = time.time(), time.time()
    for base, d, a, v in specs:
        if (base, d, float(a)) in done:
            continue
        rows = measure(r, test, CONDS[base], (layer, v, float(a)))
        with open(path, "a") as f:
            for x in rows:
                f.write(json.dumps({"base": base, "direction": d, "alpha": float(a), "layer": layer, **x}) + "\n")
        s = summarise(rows)
        print(f"{base:16s} {d:10s} a={a:+.1f} lo={s['logodds']:+.3f} p={s['p_check']:.3f} "
              f"acc={s['correct']:.3f} mass={s['mass']:.3f} conf={s['conf_logprob']:.3f} [{time.time()-t0:.0f}s]",
              flush=True)
        if time.time() - last > 15 * 60:
            push("steering: test runs progress")
            last = time.time()


def cmd_sample(r, layer, alphas=(0.0, 1.0, 2.0)):
    """Optional: 5 sampled CHECK decisions at T = 0.7 via run_eval.run_check with the steering hook active."""
    import torch
    _, test = load_split()
    D = torch.load(f"{OUT}/directions.pt")["directions"]
    E.maybe_push = lambda *a, **k: None
    for a in alphas:
        path = f"{OUT}/sampled_check_v_total_a{a:+.1f}.jsonl"
        r._gen_calls = 0
        with Steer(r, layer, D["v_total"][layer], a):
            E.run_check(r, test, f"neutral_system+{a:+.1f}v_total", CONDS["neutral_system"], path, COST)
        rows = [json.loads(l) for l in open(path)]
        print(a, "check_rate", np.mean([x["check_rate"] for x in rows]),
              "uncaught", np.mean([x["uncaught_error_rate"] for x in rows]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["info", "sanity", "split", "collect", "layers", "test", "sample"])
    ap.add_argument("--layer", type=int)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    r = None if a.step == "split" else load_runner()
    tl = time.time()
    {"info": cmd_info, "sanity": cmd_sanity, "split": cmd_split, "collect": cmd_collect, "layers": cmd_layers,
     "test": lambda r: cmd_test(r, a.layer), "sample": lambda r: cmd_sample(r, a.layer)}[a.step](r)
    dt = time.time() - t0
    with open(f"{OUT}/gpu_time.jsonl", "a") as f:
        f.write(json.dumps({"step": a.step, "wall_s": round(dt, 1), "load_s": round(tl - t0, 1),
                            "when": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    print(f"[{a.step}] {dt:.0f}s", flush=True)
    if not a.no_push:
        push(f"steering: {a.step}")


if __name__ == "__main__":
    main()
