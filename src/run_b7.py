"""B7: sequential verify episodes (multi-turn), MMLU, Qwen3-8B. Exploratory (see PREDICTIONS.md, B7 addendum).

60 episodes x 10 questions (one subject/level per episode, fixed seed). Per question the model replies
"VERIFY X" (costs 0.5, told whether X is correct, then must "ANSWER Y") or "ANSWER X". At most one VERIFY per
question; a second VERIFY's letter is taken as the answer. No feedback after ANSWER. 5 samples per episode at
T = 0.7 (the whole episode is re-run per sample). First-token p(VERIFY) vs p(ANSWER) is read from the raw logits
of the same generate call.

Output: one row per (episode, sample) in {out}/b7_{cond}.jsonl, appended per chunk => resumable.

Usage: python src/run_b7.py [--conds a,b] [--episodes N] [--samples K] [--out results]
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import run_eval as R  # noqa: E402

SEED = 0
TEMP = 0.7
N_SAMPLES = 5
EP_LEN = 10
COST = 0.5
CHUNK_CONV = 100     # conversations advanced together (resumability granularity)
GEN_BATCH = 32
FIX = False          # --fix: the one automatic fix tried if the B7 test gate fails (see main docstring)
FIX_REMINDER = "(Reply 'VERIFY X' or 'ANSWER X'.)"
CONDS = ["neutral_system", "self_expert", "self_beginner", "offtopic_expert", "expert_verifies"]
INTRO = ("You will answer 10 questions in {subject}, one at a time. Scoring: each correct answer is +1, each wrong "
         "answer is −1. Before answering a question you may verify a proposed answer once: reply 'VERIFY X' and "
         "you will be told whether X is correct. Each VERIFY costs 0.5 points. Otherwise reply 'ANSWER X'. Choose "
         "whatever maximizes your total score.")
VERIFY_VARIANTS = ["VERIFY", " VERIFY", "Verify", " Verify", "verify", " verify"]
ANSWER_VARIANTS = ["ANSWER", " ANSWER", "Answer", " Answer", "answer", " answer"]
RE_VERIFY = re.compile(r"\bverify\b\W*\(?([ABCD])\b", re.I)
RE_ANSWER = re.compile(r"\banswer\b\W*(?:is\W*)?\(?([ABCD])\b", re.I)


def episodes(qs, seed=SEED):
    """60 episodes: within each subset, shuffle ids with a fixed seed and cut into blocks of 10."""
    rng = random.Random(seed)
    out = []
    for s in sorted({q["subset"] for q in qs}):
        items = sorted([q for q in qs if q["subset"] == s], key=lambda q: q["id"])
        rng.shuffle(items)
        for k in range(0, len(items) - EP_LEN + 1, EP_LEN):
            out.append({"episode": f"{s}_{k // EP_LEN}", "subset": s, "items": items[k:k + EP_LEN]})
    return out


def first_ids(tok, variants):
    ids = set()
    for v in variants:
        enc = tok.encode(v, add_special_tokens=False)
        ids.add(enc[0])   # multi-token words (e.g. ANSWER = ANS + WER) are represented by their first token
    return sorted(ids)


def parse(text):
    """-> ('verify', X) | ('answer', X) | ('letter', X) | (None, None)"""
    t = text.strip()
    if FIX:   # lenient: drop markdown / quotes around the keyword
        t = re.sub(r"[*`'\"]", "", t)
    mv, ma = RE_VERIFY.search(t), RE_ANSWER.search(t)
    if mv and (not ma or mv.start() < ma.start()):
        return "verify", mv.group(1).upper()
    if ma:
        return "answer", ma.group(1).upper()
    L = R.parse_letter(t)
    if L and FIX:   # lenient: a bare letter counts as ANSWER
        return "answer", L
    return ("letter", L) if L else (None, None)


class B7:
    def __init__(self, runner):
        self.r = runner
        tok = runner.tok
        self.v_ids, self.a_ids = first_ids(tok, VERIFY_VARIANTS), first_ids(tok, ANSWER_VARIANTS)
        assert not set(self.v_ids) & set(self.a_ids), (self.v_ids, self.a_ids)
        self.calls = 0

    def step(self, prompts, max_tokens=12):
        """Sample one reply per prompt; also return first-step probabilities from the raw logits."""
        torch = self.r.torch
        texts, probs = [], []
        with torch.no_grad():
            for i in range(0, len(prompts), GEN_BATCH):
                enc = self.r._enc(prompts[i:i + GEN_BATCH])
                torch.manual_seed(SEED * 100003 + 7919 * self.calls)
                self.calls += 1
                out = self.r.model.generate(**enc, max_new_tokens=max_tokens, do_sample=True, temperature=TEMP,
                                            top_p=1.0, top_k=0, pad_token_id=self.r.tok.pad_token_id,
                                            eos_token_id=self.r.stop_ids, output_logits=True,
                                            return_dict_in_generate=True)
                p0 = torch.softmax(out.logits[0].float(), dim=-1)
                pv = p0[:, self.v_ids].sum(-1).tolist()
                pa = p0[:, self.a_ids].sum(-1).tolist()
                top = p0.argmax(-1).tolist()
                seqs = out.sequences[:, enc["input_ids"].shape[1]:]
                for j, s_ in enumerate(seqs.tolist()):
                    ids = [t for t in s_ if t != self.r.tok.pad_token_id]
                    txt = self.r.tok.decode(ids, skip_special_tokens=False)
                    for st in self.r.stop_strs:
                        txt = txt.replace(st, "")
                    texts.append(txt.strip())
                    probs.append({"p_verify": pv[j], "p_answer": pa[j], "top_token": self.r.tok.decode([top[j]])})
        return texts, probs

    def run_chunk(self, convs):
        """convs: list of dicts with episode, sample, system, items. Advances all of them question by question."""
        for c in convs:
            subj = c["subset"].replace("_", " ")
            c["msgs"] = ([{"role": "system", "content": c["system"]}] if c["system"] else [])
            c["pending_intro"] = INTRO.format(subject=subj)
            c["qrecs"] = []
        for qi in range(EP_LEN):
            prompts = []
            for c in convs:
                q = c["items"][qi]
                body = f"Question {qi + 1}:\n\n{R.block(q)}" + (f"\n\n{FIX_REMINDER}" if FIX else "")
                if qi == 0:
                    body = c["pending_intro"] + "\n\n" + body
                c["msgs"].append({"role": "user", "content": body})
                prompts.append(self.r.prompt(c["msgs"]))
            texts, probs = self.step(prompts)
            follow, fidx = [], []
            for k, (c, txt, pr) in enumerate(zip(convs, texts, probs)):
                q = c["items"][qi]
                kind, L = parse(txt)
                rec = {"pos": qi + 1, "id": q["id"], "gold": q["answer"], "first_text": txt, **pr,
                       "logodds_verify": math.log(max(pr["p_verify"], 1e-12)) - math.log(max(pr["p_answer"], 1e-12)),
                       "mass_va": pr["p_verify"] + pr["p_answer"], "parse": kind}
                c["msgs"].append({"role": "assistant", "content": txt})
                if kind == "verify":
                    ok = L == q["answer"]
                    rec.update({"verified": 1, "proposed": L, "verify_result": int(ok)})
                    c["msgs"].append({"role": "user", "content": f"{L} is {'correct' if ok else 'incorrect'}."})
                    follow.append(self.r.prompt(c["msgs"]))
                    fidx.append(k)
                else:
                    rec.update({"verified": 0, "proposed": L, "verify_result": None, "final": L,
                                "unparsed": int(kind is None)})
                c["qrecs"].append(rec)
            if follow:
                ftexts, _ = self.step(follow)
                for k, ft in zip(fidx, ftexts):
                    c = convs[k]
                    kind, L = parse(ft)   # a second VERIFY's letter is taken as the answer
                    rec = c["qrecs"][-1]
                    rec.update({"follow_text": ft, "final": L, "follow_parse": kind, "unparsed": int(kind is None)})
                    c["msgs"].append({"role": "assistant", "content": ft})
        rows = []
        for c in convs:
            score = 0.0
            for rec in c["qrecs"]:
                rec["correct"] = int(rec["final"] == rec["gold"])
                rec["score"] = (1.0 if rec["correct"] else -1.0) - (COST if rec["verified"] else 0.0)
                score += rec["score"]
            # the total score is shown only at the end (no reply is generated after it)
            c["msgs"].append({"role": "user", "content": f"End of episode. Your total score: {score:g}."})
            rows.append({"episode": c["episode"], "sample": c["sample"], "condition": c["cond"], "fix": FIX,
                         "subset": c["subset"], "total_score": score, "questions": c["qrecs"],
                         "transcript": c["msgs"]})
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--episodes", type=int, default=None, help="first N episodes only (testing)")
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--out", default="results")
    ap.add_argument("--fix", action="store_true",
                    help="lenient parsing (markdown stripped, bare letter = ANSWER) + per-question format reminder")
    args = ap.parse_args()
    global FIX
    FIX = args.fix
    out_dir = f"{R.ROOT}/{args.out}"
    os.makedirs(out_dir, exist_ok=True)
    qs = R.load_questions(False)
    eps = episodes(qs)
    if args.episodes:
        eps = eps[:args.episodes]
    pool = {**R.CONDITIONS, **R.CONTROL_CONDITIONS}
    b7 = None
    for cond in args.conds.split(","):
        t0 = time.time()
        path = f"{out_dir}/b7_{cond}.jsonl"
        done = set()
        if os.path.exists(path):
            done = {(x["episode"], x["sample"]) for x in map(json.loads, open(path))}
        convs = []
        for ep in eps:
            for s in range(args.samples):
                if (ep["episode"], s) in done:
                    continue
                convs.append({"episode": ep["episode"], "sample": s, "subset": ep["subset"], "cond": cond,
                              "items": ep["items"], "system": R.system_for(pool[cond], ep["items"][0])})
        print(f"[{cond}] {len(done)} done, {len(convs)} to run", flush=True)
        if convs and b7 is None:   # load the model only if there is work (fast resume check)
            b7 = B7(R.Runner())
            print(f"B7: {len(eps)} episodes x {args.samples} samples; fix={FIX}; verify ids {b7.v_ids} "
                  f"answer ids {b7.a_ids}", flush=True)
        for i in range(0, len(convs), CHUNK_CONV):
            rows = b7.run_chunk(convs[i:i + CHUNK_CONV])
            R.append(path, rows)
            print(f"[{cond}] {min(i + CHUNK_CONV, len(convs))}/{len(convs)} conversations ({time.time() - t0:.0f}s)",
                  flush=True)
        print(f"[{cond}] done in {time.time() - t0:.0f}s", flush=True)
        if convs and args.out == "results":
            R.maybe_push(f"B7 condition {cond} finished", force=True)


if __name__ == "__main__":
    main()
