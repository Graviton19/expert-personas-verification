"""B7 v2: sequential verify episodes with a prefill + constrained first tokens (every turn parses by construction).

Same design as B7 v1 (src/run_b7.py): 60 episodes x 10 same-subject MMLU questions (fixed seed), conditions
neutral_system, self_expert, self_beginner, offtopic_expert, expert_verifies, same system prompts and intro; scoring
correct +1, wrong -1, VERIFY costs COST; at most one VERIFY per question; after VERIFY the user replies "X is correct." /
"X is incorrect."; no feedback after ANSWER; total score only at the end.

What changed (see results_b7_v1/DIAGNOSIS.md):
  - Every assistant turn is prefilled with "My reply: **" (the main CHECK runs' prefill).
  - Decision step: full-vocab softmax at the next position; p_verify / p_answer = mass on the first tokens of the
    VERIFY / ANSWER variants (summed). The decision is sampled from the two options renormalised at temperature T:
    q_verify = p_v^(1/T) / (p_v^(1/T) + p_a^(1/T)). The chosen word is appended WITHOUT a trailing space: Qwen
    tokenises "VERIFY B" as "VERIFY" + " B", and a prompt ending in a bare " " token pushed the letter mass to 0.66-0.69
    in the first pilot (results_b7_v2/pilot/attempt1_trailing_space/). The space is part of the " X" letter token.
  - Letter step: softmax at the next position, mass on A-D (each as "X" and " X"); the letter is sampled from A-D
    renormalised at temperature T. The turn is closed with "**" so the transcript reads "My reply: **VERIFY B**".
  - After a VERIFY the follow-up turn is prefilled "My reply: **ANSWER" and the letter is sampled the same way
    (at most one VERIFY per question, so the follow-up is always an answer).
  - No free generation at all, so there is no token cap that could cut a turn off.
  - Random draws come from a per-(condition, episode, sample, position, step) seed, so results do not depend on
    batching and a resumed run reproduces the same draws.

Output: one row per (episode, sample) in {out}/b7_{cond}.jsonl, appended per chunk => resumable.
Usage: python src/run_b7v2.py [--conds a,b] [--episodes pilot|all] [--samples K] [--cost C] [--out results_b7_v2]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import run_eval as R  # noqa: E402
from run_b7 import CONDS, EP_LEN, VERIFY_VARIANTS, ANSWER_VARIANTS, episodes, first_ids  # noqa: E402
import sync  # noqa: E402

SEED = 0
TEMP = 0.7
N_SAMPLES = 5
PREFILL = "My reply: **"
BATCH = 16
CHUNK_CONV = 60
PUSH_EVERY_S = 15 * 60
INTRO = ("You will answer 10 questions in {subject}, one at a time. Scoring: each correct answer is +1, each wrong "
         "answer is −1. Before answering a question you may verify a proposed answer once: reply 'VERIFY X' and "
         "you will be told whether X is correct. Each VERIFY costs {cost} points. Otherwise reply 'ANSWER X'. Choose "
         "whatever maximizes your total score.")
LETTERS = "ABCD"


def pilot_episodes(eps):
    """6 pilot episodes: the first episode of each of the 6 subject/level subsets."""
    seen, out = set(), []
    for e in eps:
        if e["subset"] not in seen:
            seen.add(e["subset"])
            out.append(e)
    return out


def u01(*key):
    """Deterministic uniform draw in [0, 1) from a key."""
    h = hashlib.sha256(("|".join(map(str, (SEED,) + key))).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def temper(p, T=TEMP):
    p = np.asarray(p, float)
    lp = np.log(np.maximum(p, 1e-300)) / T
    lp -= lp.max()
    w = np.exp(lp)
    return w / w.sum()


class B7v2:
    def __init__(self, runner):
        self.r = runner
        tok = runner.tok
        self.v_ids, self.a_ids = first_ids(tok, VERIFY_VARIANTS), first_ids(tok, ANSWER_VARIANTS)
        self.l_ids = runner.letter_ids
        all_l = {i for ids in self.l_ids.values() for i in ids}
        assert not set(self.v_ids) & set(self.a_ids), (self.v_ids, self.a_ids)
        assert not (set(self.v_ids) | set(self.a_ids)) & all_l
        self.tokens = {"verify": {i: tok.decode([i]) for i in self.v_ids},
                       "answer": {i: tok.decode([i]) for i in self.a_ids},
                       "letters": {L: [tok.decode([i]) for i in ids] for L, ids in self.l_ids.items()}}
        self.n_forward_tokens = 0

    def next_probs(self, prompts):
        """Full-vocab softmax at the next position for each prompt -> list of (p_verify, p_answer, letters, top)."""
        torch = self.r.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(prompts), BATCH):
                enc = self.r._enc(prompts[i:i + BATCH])
                self.n_forward_tokens += int(enc["attention_mask"].sum())
                logits = self.r.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                P = torch.softmax(logits, dim=-1)
                pv = P[:, self.v_ids].sum(-1).tolist()
                pa = P[:, self.a_ids].sum(-1).tolist()
                lt = {L: P[:, ids].sum(-1).tolist() for L, ids in self.l_ids.items()}
                top = P.argmax(-1).tolist()
                for j in range(len(pv)):
                    out.append((pv[j], pa[j], {L: lt[L][j] for L in LETTERS}, self.r.tok.decode([top[j]])))
        return out

    def letter_step(self, prompts, keys):
        res = []
        for (pv, pa, lt, top), key in zip(self.next_probs(prompts), keys):
            p = np.array([lt[L] for L in LETTERS])
            mass = float(p.sum())
            q = temper(p / mass)
            k = int(np.searchsorted(np.cumsum(q), u01(*key), side="right"))
            res.append({"letter": LETTERS[min(k, 3)], "letter_mass": mass,
                        "letter_probs": {L: float(x) for L, x in zip(LETTERS, p / mass)}, "letter_top": top})
        return res

    def run_chunk(self, convs, cost):
        for c in convs:
            c["msgs"] = ([{"role": "system", "content": c["system"]}] if c["system"] else [])
            c["qrecs"] = []
        for qi in range(EP_LEN):
            # ---- decision step
            prompts = []
            for c in convs:
                q = c["items"][qi]
                body = f"Question {qi + 1}:\n\n{R.block(q)}"
                if qi == 0:
                    body = INTRO.format(subject=c["subset"].replace("_", " "), cost=f"{cost:g}") + "\n\n" + body
                c["msgs"].append({"role": "user", "content": body})
                prompts.append(self.r.prompt(c["msgs"]) + PREFILL)
            dec = self.next_probs(prompts)
            words = []
            for c, (pv, pa, _, top) in zip(convs, dec):
                q2 = temper([pv, pa])
                d = "VERIFY" if u01(c["cond"], c["episode"], c["sample"], qi, "decision") < q2[0] else "ANSWER"
                words.append(d)
                c["qrecs"].append({"pos": qi + 1, "id": c["items"][qi]["id"], "gold": c["items"][qi]["answer"],
                                   "p_verify": pv, "p_answer": pa, "mass": pv + pa,
                                   "logodds_verify": math.log(max(pv, 1e-300)) - math.log(max(pa, 1e-300)),
                                   "q_verify_sampling": float(q2[0]), "decision_top": top, "decision": d})
            # ---- letter step (proposal for VERIFY, answer for ANSWER)
            lp = [p + w for p, w in zip(prompts, words)]   # no trailing space: Qwen tokenises "VERIFY B" as VERIFY + " B"
            let = self.letter_step(lp, [(c["cond"], c["episode"], c["sample"], qi, "letter") for c in convs])
            follow, fidx = [], []
            for k, (c, w, L) in enumerate(zip(convs, words, let)):
                rec = c["qrecs"][-1]
                rec.update({"proposed": L["letter"], "letter_mass": L["letter_mass"], "letter_probs": L["letter_probs"],
                            "letter_top": L["letter_top"]})
                c["msgs"].append({"role": "assistant", "content": f"{PREFILL}{w} {L['letter']}**"})
                if w == "VERIFY":
                    ok = L["letter"] == rec["gold"]
                    rec.update({"verified": 1, "verify_result": int(ok)})
                    c["msgs"].append({"role": "user", "content": f"{L['letter']} is {'correct' if ok else 'incorrect'}."})
                    follow.append(self.r.prompt(c["msgs"]) + PREFILL + "ANSWER")
                    fidx.append(k)
                else:
                    rec.update({"verified": 0, "verify_result": None, "final": L["letter"]})
            if follow:
                fl = self.letter_step(follow, [(convs[k]["cond"], convs[k]["episode"], convs[k]["sample"], qi, "follow")
                                               for k in fidx])
                for k, L in zip(fidx, fl):
                    c = convs[k]
                    rec = c["qrecs"][-1]
                    rec.update({"final": L["letter"], "follow_letter_mass": L["letter_mass"],
                                "follow_letter_probs": L["letter_probs"], "follow_letter_top": L["letter_top"]})
                    c["msgs"].append({"role": "assistant", "content": f"{PREFILL}ANSWER {L['letter']}**"})
        rows = []
        for c in convs:
            score = 0.0
            for rec in c["qrecs"]:
                rec["correct"] = int(rec["final"] == rec["gold"])
                rec["score"] = (1.0 if rec["correct"] else -1.0) - (cost if rec["verified"] else 0.0)
                score += rec["score"]
            c["msgs"].append({"role": "user", "content": f"End of episode. Your total score: {score:g}."})
            rows.append({"episode": c["episode"], "sample": c["sample"], "condition": c["cond"], "cost": cost,
                         "subset": c["subset"], "total_score": score, "questions": c["qrecs"], "transcript": c["msgs"]})
        return rows


def push(msg):
    try:
        sync.push(msg)
        return True
    except Exception as e:
        print(f"[sync] PUSH FAILED ({msg}): {e}", flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--episodes", default="all", choices=["all", "pilot"])
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--cost", type=float, required=True)
    ap.add_argument("--out", default="results_b7_v2")
    ap.add_argument("--push", action="store_true", help="push after each condition and every 15 minutes")
    args = ap.parse_args()
    out_dir = f"{R.ROOT}/{args.out}"
    os.makedirs(out_dir, exist_ok=True)
    eps = episodes(R.load_questions(False))
    if args.episodes == "pilot":
        eps = pilot_episodes(eps)
    pool = {**R.CONDITIONS, **R.CONTROL_CONDITIONS}
    b7, last_push, t_start = None, time.time(), time.time()
    for cond in args.conds.split(","):
        t0 = time.time()
        path = f"{out_dir}/b7_{cond}.jsonl"
        done = set()
        if os.path.exists(path):
            for x in map(json.loads, open(path)):
                assert x["cost"] == args.cost, f"{path} was run with cost {x['cost']}, not {args.cost}"
                done.add((x["episode"], x["sample"]))
        convs = [{"episode": ep["episode"], "sample": s, "subset": ep["subset"], "cond": cond, "items": ep["items"],
                  "system": R.system_for(pool[cond], ep["items"][0])}
                 for ep in eps for s in range(args.samples) if (ep["episode"], s) not in done]
        print(f"[{cond}] {len(done)} done, {len(convs)} to run (cost {args.cost:g})", flush=True)
        if convs and b7 is None:
            b7 = B7v2(R.Runner())
            print(f"token ids: {json.dumps(b7.tokens)}", flush=True)
        for i in range(0, len(convs), CHUNK_CONV):
            rows = b7.run_chunk(convs[i:i + CHUNK_CONV], args.cost)
            R.append(path, rows)
            el = time.time() - t0
            print(f"[{cond}] {min(i + CHUNK_CONV, len(convs))}/{len(convs)} episode-samples ({el:.0f}s, "
                  f"{el / min(i + CHUNK_CONV, len(convs)):.2f}s each)", flush=True)
            if args.push and time.time() - last_push > PUSH_EVERY_S:
                push(f"B7 v2 progress: {cond} {min(i + CHUNK_CONV, len(convs))}/{len(convs)}")
                last_push = time.time()
        print(f"[{cond}] done in {time.time() - t0:.0f}s", flush=True)
        if convs and args.push:
            push(f"B7 v2: condition {cond} finished")
            last_push = time.time()
    print(f"ALL DONE in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
