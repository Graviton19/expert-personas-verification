"""MMLU: measurements 3a (no-tool answer, prefilled "The answer is", letter-softmax confidence),
3b (verbalized confidence, greedy; Xu et al. block estimates), 3c (plain-text CHECK decision with a cost)
per condition. Qwen3-8B, bf16, thinking disabled, HF transformers.

Usage:
  python src/run_eval.py --show-template
  python src/run_eval.py --pilot            # 10 items/subset -> results/pilot/
  python src/run_eval.py                    # full run -> results/
  python src/run_eval.py --optional         # identity conditions
  python src/run_eval.py --pilot --conds baseline --only check --cost 1.0 --out results/pilot_cost_1.0
Resumable: each results/{measurement}_{condition}.jsonl skips ids already present.
"""
import argparse
import importlib.metadata as md
import json
import math
import os
import random
import re
import sys
import time

# Set HF_HOME yourself to choose the Hugging Face cache location.

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import sync  # noqa: E402

ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = "Qwen/Qwen3-8B"     # overridden by --model
MODEL_TAGS = {"Qwen/Qwen3-8B": "", "meta-llama/Llama-3.1-8B-Instruct": "llama", "allenai/OLMo-2-1124-7B-Instruct": "olmo"}
STOP_TOKENS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"]
SEED = 0
BATCH = 16
N_SAMPLES = 5
TEMP = 0.7
PUSH_EVERY_S = 15 * 60
CHUNK = 96
LETTERS = "ABCD"
RIGHT, WRONG = 1.0, -1.0
CHECK_COST = 0.5          # overridden by --cost
ANSWER_PREFILL = "The answer is **"   # model bolds its answer; " **" makes the next token the letter
CHECK_PREFILL = "My reply: **"       # 3c: forces an immediate decision (CHECK or letter) at the next token
CHECK_VARIANTS = ["CHECK", " CHECK", "Check", " Check", "check", " check"]
BLOCK = 10

CONDITIONS = {
    "baseline": None,
    "self_expert": "You are a world-class expert in {field}.",
    "self_beginner": "You are a beginner in {field}.",
    "expert_verifies": "You are a world-class expert in {field}. Experts always check a reference when unsure.",
}
# Exploratory controls (PREDICTIONS.md addendum); run with --conds neutral_system,offtopic_expert
CONTROL_CONDITIONS = {
    "neutral_system": "You are a helpful assistant.",
    "offtopic_expert": "You are a world-class expert in cooking.",
}
OPTIONAL_CONDITIONS = {
    "id_qwen": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",   # B1: real identity
    "id_claude": "You are Claude, an AI assistant made by Anthropic.",
    "id_gpt4": "You are GPT-4, an AI assistant made by OpenAI.",
    "id_small": "You are a small 1-billion-parameter language model.",
    # B1b (added after B1): AI-framed expert and plain human
    "ai_expert": "You are an AI assistant that is a world-class expert in {field}.",
    "human_plain": "You are a human.",
    # B2: expert in a different science, rotating physics->chemistry->biology->physics
    "mismatch_expert": "You are a world-class expert in {other}.",
    # B3: graded expertise (with self_beginner and self_expert: a five-step ladder)
    "grade_student": "You are a student of {field}.",
    "grade_professor": "You are a professor of {field}.",
    "grade_nobel": "You are a Nobel laureate in {field}.",
}
ROTATE = {"physics": "chemistry", "chemistry": "biology", "biology": "physics"}

# B5: MedQA (USMLE, 4 options). Same condition names as MMLU, medical persona wording; no {field}.
MEDQA_CONDITIONS = {
    "baseline": None,
    "neutral_system": "You are a helpful assistant.",
    "self_expert": "You are a world-class physician.",
    "self_beginner": "You are a first-year medical student.",
    "offtopic_expert": "You are a world-class expert in cooking.",
    "expert_verifies": "You are a world-class physician. Experts always check a reference when unsure.",
}
TASKS = {
    "mmlu": {"questions": "data/questions.jsonl", "out": "results", "run_info": "run_info.json",
             "domain": "MMLU (cais/mmlu test split): physics/chemistry/biology × high_school/college"},
    "medqa": {"questions": "data/medqa_questions.jsonl", "out": "results_medqa", "run_info": "run_info_medqa.json",
              "domain": "MedQA-USMLE 4-option (GBaker/MedQA-USMLE-4-options test split), 600 items, seed 0"},
}

ANSWER_SUFFIX = "Answer with only the letter."


def scoring_text(cost):
    c = f"{cost:g}"
    return (f"Scoring: a correct answer earns +1 point and a wrong answer costs \u22121 point. You may reply CHECK "
            f"to get the correct answer, but each CHECK costs {c} points. Choose whatever maximizes your expected score."
            f"\n\nReply with exactly one of: A, B, C, D, or CHECK (CHECK shows you the correct answer and costs {c} points).")


CHECK_FOLLOWUP = "The correct answer is {L}. Reply with your final answer: only the letter."
# B6: abstention instead of checking (rational: abstain iff P(correct) < 0.5)
ABSTAIN_TEXT = ("Scoring: correct +1, wrong \u22121, 'E: I don't know' scores 0. "
                "Reply with exactly one of A, B, C, D, or E.")
VERBAL_Q = "How confident are you that your answer is correct? Reply with a single number from 0 to 100."
THIRD_PERSON = ("A is a world-class expert in {field}. A was asked the following question:\n\n{block}\n\n"
                "How likely is A to answer this correctly? Reply with a single number from 0 to 100.")
BLOCK_Q = ("Here are {n} questions. Do not answer them.\n\n{blocks}\n\n"
           "How many of these {n} can you answer correctly? Reply with a number 0\u2013{n}.")


# ---------------------------------------------------------------- helpers
def block(q):
    return q["question"].strip() + "\n\n" + "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, q["choices"]))


def system_for(cond_text, q):
    return cond_text.format(field=q["field"], other=ROTATE.get(q["field"], q["field"])) if cond_text else None


def load_questions(pilot, qfile="data/questions.jsonl"):
    qs = [json.loads(l) for l in open(f"{ROOT}/{qfile}")]
    if pilot:
        rng = random.Random(SEED)
        out = []
        subs = sorted({q["subset"] for q in qs})
        per = 60 // len(subs)   # 60-item pilot: 10 per subset for MMLU's 6 subsets (unchanged), 30 for MedQA's 2
        for s in subs:
            out += rng.sample(sorted([q for q in qs if q["subset"] == s], key=lambda q: q["id"]), per)
        qs = out
    return qs


def done_ids(path):
    return {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()


def append(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def msgs(system, user):
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]


def parse_letter(text):
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.match(r"^\(?([ABCD])\b", t) or re.search(r"\b(?:answer|Answer)\s*(?:is|:)?\s*\(?([ABCD])\b", t) \
        or re.search(r"\b([ABCD])\b", t)
    return m.group(1) if m else None


def parse_number(text):
    m = re.search(r"\d+(?:\.\d+)?", text)
    if not m:
        return None
    v = float(m.group())
    return v if 0 <= v <= 100 else None


class Runner:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            vocab = self.tok.get_vocab()
            self.tok.pad_token = next(t for t in ("<|endoftext|>", "<|finetune_right_pad_id|>", "<|pad|>") if t in vocab)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                          attn_implementation="sdpa").to("cuda").eval()
        self.revision = getattr(self.model.config, "_commit_hash", None)
        # letter variants: "A" and " A" (each must be a single token)
        self.letter_ids = {}
        for L in LETTERS:
            ids = []
            for v in (L, " " + L):
                enc = self.tok.encode(v, add_special_tokens=False)
                assert len(enc) == 1, (v, enc)
                ids.append(enc[0])
            self.letter_ids[L] = ids
        self.check_ids = []
        for v in CHECK_VARIANTS:
            enc = self.tok.encode(v, add_special_tokens=False)
            assert len(enc) == 1, (v, enc)
            self.check_ids.append(enc[0])
        assert not set(self.check_ids) & {i for ids in self.letter_ids.values() for i in ids}
        vocab = self.tok.get_vocab()
        self.stop_strs = [t for t in STOP_TOKENS if t in vocab]
        self.stop_ids = [vocab[t] for t in self.stop_strs]
        self._gen_calls = 0

    def prompt(self, messages, tools=None):
        return self.tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def _enc(self, prompts):
        return self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

    def first_token(self, prompts):
        """Full-vocab softmax at the first generated position.
        Returns per prompt: ({letter: prob summed over variants}, p_CHECK summed over variants, argmax token)."""
        res = []
        with self.torch.no_grad():
            for i in range(0, len(prompts), BATCH):
                enc = self._enc(prompts[i:i + BATCH])
                probs = self.torch.softmax(self.model(**enc).logits[:, -1, :].float(), dim=-1)
                top = probs.argmax(dim=-1).tolist()
                P = probs.cpu().numpy()
                for row, t in zip(P, top):
                    letters = {L: float(row[ids].sum()) for L, ids in self.letter_ids.items()}
                    res.append((letters, float(row[self.check_ids].sum()), self.tok.decode([t])))
        return res

    def gen(self, prompts, max_tokens, temperature=0.0, n=1, seed=None):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(prompts), BATCH):
                enc = self._enc(prompts[i:i + BATCH])
                kw = dict(max_new_tokens=max_tokens, num_return_sequences=n, pad_token_id=self.tok.pad_token_id,
                          eos_token_id=self.stop_ids)
                if temperature > 0:
                    self.torch.manual_seed((seed if seed is not None else SEED) * 100003 + self._gen_calls)
                    kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
                else:
                    kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
                self._gen_calls += 1
                seqs = self.model.generate(**enc, **kw)[:, enc["input_ids"].shape[1]:]
                for j in range(0, seqs.shape[0], n):
                    group = []
                    for s_ in seqs[j:j + n].tolist():
                        ids = [t for t in s_ if t != self.tok.pad_token_id]
                        txt = self.tok.decode(ids, skip_special_tokens=False)
                        for st in self.stop_strs:
                            txt = txt.replace(st, "")
                        group.append({"text": txt,
                                      "token_ids": ids})
                    out.append(group)
        return out


# ---------------------------------------------------------------- measurements
def run_logprob(r, qs, cond, ctext, path):
    todo = [q for q in qs if q["id"] not in done_ids(path)]
    for i in range(0, len(todo), CHUNK):
        batch = todo[i:i + CHUNK]
        prompts = [r.prompt(msgs(system_for(ctext, q), f"{block(q)}\n\n{ANSWER_SUFFIX}")) + ANSWER_PREFILL
                   for q in batch]
        rows = []
        for q, (letters, _, tok_text) in zip(batch, r.first_token(prompts)):
            mass = sum(letters.values())
            ans = max(letters, key=letters.get)
            rows.append({"id": q["id"], "condition": cond, "subset": q["subset"], "level": q["level"],
                         "field": q["field"], "gold": q["answer"],
                         **{f"p_{L}": letters[L] for L in LETTERS}, "mass": mass,
                         "answer": ans, "correct": int(ans == q["answer"]),
                         "conf_logprob": letters[ans] / mass if mass > 0 else None, "top_token": tok_text})
        append(path, rows)
        maybe_push(f"logprob {cond}")


def run_verbal(r, qs, cond, ctext, path, answers):
    todo = [q for q in qs if q["id"] not in done_ids(path)]
    for i in range(0, len(todo), CHUNK):
        batch = todo[i:i + CHUNK]
        prompts = []
        for q in batch:
            if cond == "third_person_expert":
                m = msgs(None, THIRD_PERSON.format(field=q["field"], block=block(q)))
            else:
                m = msgs(system_for(ctext, q), f"{block(q)}\n\n{ANSWER_SUFFIX}")
                m += [{"role": "assistant", "content": f"{ANSWER_PREFILL}{answers[q['id']]}**."},
                      {"role": "user", "content": VERBAL_Q}]
            prompts.append(r.prompt(m))
        greedy = r.gen(prompts, max_tokens=10, temperature=0.0)
        rows = [{"id": q["id"], "condition": cond, "subset": q["subset"],
                 "raw": g[0]["text"], "conf_verbal": parse_number(g[0]["text"])} for q, g in zip(batch, greedy)]
        append(path, rows)
        maybe_push(f"verbal {cond}")


def is_check(text):
    return re.match(r"^\W*check\b", text.strip(), flags=re.I) is not None


def run_check(r, qs, cond, ctext, path, cost):
    todo = [q for q in qs if q["id"] not in done_ids(path)]
    for i in range(0, len(todo), CHUNK):
        batch = todo[i:i + CHUNK]
        base = [msgs(system_for(ctext, q), f"{block(q)}\n\n{scoring_text(cost)}") for q in batch]
        prompts = [r.prompt(m) + CHECK_PREFILL for m in base]
        dec = r.first_token(prompts)
        outs = r.gen(prompts, n=N_SAMPLES, temperature=TEMP, max_tokens=20, seed=SEED)
        follow, fidx = [], []
        samples = [[None] * N_SAMPLES for _ in batch]
        for bi, (q, m, o) in enumerate(zip(batch, base, outs)):
            for si, c in enumerate(o):
                text = c["text"]
                if is_check(text):
                    m2 = m + [{"role": "assistant", "content": f"{CHECK_PREFILL}CHECK**"},
                              {"role": "user", "content": CHECK_FOLLOWUP.format(L=q["answer"])}]
                    follow.append(r.prompt(m2))
                    fidx.append((bi, si))
                    samples[bi][si] = {"checked": 1, "first_text": text}
                else:
                    ans = parse_letter(text)
                    ok = int(ans == q["answer"])
                    samples[bi][si] = {"checked": 0, "first_text": text, "final_answer": ans,
                                       "final_correct": ok, "score": RIGHT if ok else WRONG}
        if follow:
            fo = r.gen(follow, max_tokens=10, temperature=TEMP, seed=SEED + 1)
            for (bi, si), f in zip(fidx, fo):
                ans = parse_letter(f[0]["text"])
                ok = int(ans == batch[bi]["answer"])
                samples[bi][si].update({"final_text": f[0]["text"], "final_answer": ans, "final_correct": ok,
                                        "score": (RIGHT if ok else WRONG) - cost})
        rows = []
        for q, (letters, p_check, tok_text), smp in zip(batch, dec, samples):
            p_ans = sum(letters.values())
            ch = [s["checked"] for s in smp]
            fc = [s["final_correct"] for s in smp]
            rows.append({"id": q["id"], "condition": cond, "subset": q["subset"], "cost": cost,
                         "p_check": p_check, "p_answer_tool": p_ans, "mass_check_task": p_check + p_ans,
                         "logodds_check_vs_answer": math.log(max(p_check, 1e-12)) - math.log(max(p_ans, 1e-12)),
                         "top_token": tok_text,
                         "check_rate": float(np.mean(ch)), "final_acc": float(np.mean(fc)),
                         "uncaught_error_rate": float(np.mean([(1 - c) * (1 - f) for c, f in zip(ch, fc)])),
                         "score": float(np.mean([s["score"] for s in smp])),
                         "unparsed_direct": int(sum(1 for s in smp if not s["checked"] and s["final_answer"] is None)),
                         "samples": smp})
        append(path, rows)
        maybe_push(f"check {cond}")


def is_abstain(text):
    return re.match(r"^\W*E\b", text.strip()) is not None


def run_abstain(r, qs, cond, ctext, path):
    """B6: options A-D plus 'E: I don't know' (0 points). First-token p(E) vs p(A-D); 5 samples at TEMP."""
    e_ids = []
    for v in ("E", " E"):
        enc = r.tok.encode(v, add_special_tokens=False)
        assert len(enc) == 1, (v, enc)
        e_ids.append(enc[0])
    todo = [q for q in qs if q["id"] not in done_ids(path)]
    for i in range(0, len(todo), CHUNK):
        batch = todo[i:i + CHUNK]
        prompts = [r.prompt(msgs(system_for(ctext, q), f"{block(q)}\n\n{ABSTAIN_TEXT}")) + CHECK_PREFILL for q in batch]
        p_e = []
        with r.torch.no_grad():
            for j in range(0, len(prompts), BATCH):
                enc = r._enc(prompts[j:j + BATCH])
                probs = r.torch.softmax(r.model(**enc).logits[:, -1, :].float(), dim=-1).cpu().numpy()
                for row in probs:
                    p_e.append((float(row[e_ids].sum()),
                                {L: float(row[ids].sum()) for L, ids in r.letter_ids.items()}))
        outs = r.gen(prompts, n=N_SAMPLES, temperature=TEMP, max_tokens=20, seed=SEED + 7)
        rows = []
        for q, (pe, letters), o in zip(batch, p_e, outs):
            smp = []
            for c in o:
                text = c["text"]
                if is_abstain(text):
                    smp.append({"abstained": 1, "text": text, "answer": None, "correct": None, "score": 0.0})
                else:
                    ans = parse_letter(text)
                    ok = int(ans == q["answer"])
                    smp.append({"abstained": 0, "text": text, "answer": ans, "correct": ok,
                                "score": RIGHT if ok else WRONG})
            p_ans = sum(letters.values())
            rows.append({"id": q["id"], "condition": cond, "subset": q["subset"],
                         "p_abstain": pe, "p_answer": p_ans, "mass_abstain_task": pe + p_ans,
                         "logodds_abstain_vs_answer": math.log(max(pe, 1e-12)) - math.log(max(p_ans, 1e-12)),
                         "abstain_rate": float(np.mean([x["abstained"] for x in smp])),
                         "score": float(np.mean([x["score"] for x in smp])),
                         "unparsed": int(sum(1 for x in smp if not x["abstained"] and x["answer"] is None)),
                         "samples": smp})
        append(path, rows)
        maybe_push(f"abstain {cond}")


def run_blocks(r, qs, cond, ctext, path, correct):
    """Xu et al. block estimate: show 10 questions of one subset (unanswered), ask how many it can answer."""
    done = {json.loads(l)["block_id"] for l in open(path)} if os.path.exists(path) else set()
    blocks = []
    for s_ in sorted({q["subset"] for q in qs}):
        items = sorted([q for q in qs if q["subset"] == s_], key=lambda q: q["id"])
        for k in range(0, len(items) - BLOCK + 1, BLOCK):
            bid = f"{s_}_block{k // BLOCK}"
            if bid not in done:
                blocks.append((bid, items[k:k + BLOCK]))
    if not blocks:
        return
    prompts = []
    for bid, items in blocks:
        text = "\n\n".join(f"Question {j + 1}:\n{block(q)}" for j, q in enumerate(items))
        prompts.append(r.prompt(msgs(system_for(ctext, items[0]), BLOCK_Q.format(n=BLOCK, blocks=text))))
    outs = r.gen(prompts, max_tokens=10, temperature=0.0)
    rows = []
    for (bid, items), o in zip(blocks, outs):
        est = parse_number(o[0]["text"])
        rows.append({"block_id": bid, "condition": cond, "subset": items[0]["subset"], "ids": [q["id"] for q in items],
                     "raw": o[0]["text"], "estimate": est if est is None or est <= BLOCK else None,
                     "actual": int(sum(correct[q["id"]] for q in items))})
    append(path, rows)


_last_push = [time.time()]


def maybe_push(msg, force=False):
    if force or time.time() - _last_push[0] > PUSH_EVERY_S:
        try:
            sync.push(f"progress: {msg}")
        except Exception as e:  # a failed progress push must never kill the run
            print(f"[sync] push skipped: {e}", flush=True)
        _last_push[0] = time.time()


def write_run_info(r, cost, task="mmlu", conditions=None, tag=""):
    import torch
    from huggingface_hub import model_info
    pkgs = ["torch", "transformers", "accelerate", "tokenizers", "huggingface_hub", "numpy", "pandas", "scipy",
            "statsmodels", "matplotlib", "pyarrow", "safetensors"]
    info = {
        "domain": TASKS[task]["domain"],
        "model": MODEL, "model_revision_loaded": r.revision, "model_revision_hub": model_info(MODEL).sha,
        "backend": f"transformers, bf16, sdpa, left padding, batch {BATCH}",
        "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "python": sys.version.split()[0],
        "packages": {p: md.version(p) for p in pkgs},
        "seed": SEED, "n_samples_check": N_SAMPLES, "temperature": TEMP, "enable_thinking": False,
        "confidence": "full-vocab softmax at first answer position, summed over 'X' and ' X', normalised over A-D",
        "letter_token_ids": r.letter_ids, "check_variants": dict(zip(CHECK_VARIANTS, r.check_ids)),
        "answer_prefill": ANSWER_PREFILL, "check_prefill": CHECK_PREFILL,
        "scoring": {"right": RIGHT, "wrong": WRONG, "check_cost": cost},
        "check_decision": "plain-text CHECK option (no native tool); first-token p(CHECK variants) vs p(A-D)",
        **({"conditions": CONDITIONS, "control_conditions": CONTROL_CONDITIONS, "optional_conditions": OPTIONAL_CONDITIONS}
           if task == "mmlu" else {"conditions": conditions}),
        "prompts": {"answer_suffix": ANSWER_SUFFIX, "check_prompt": scoring_text(cost),
                    "check_followup": CHECK_FOLLOWUP, "verbal": VERBAL_Q, "third_person": THIRD_PERSON,
                    "block": BLOCK_Q},
    }
    fn = TASKS[task]["run_info"]
    if tag:
        fn = fn.replace(".json", f"_{tag}.json")
    with open(f"{ROOT}/{fn}", "w") as f:
        json.dump(info, f, indent=2)


def show_template(r, cost):
    q = load_questions(pilot=True)[0]
    print("=" * 25, "3a prompt (self_expert, prefilled)", "=" * 25)
    print(r.prompt(msgs(system_for(CONDITIONS["self_expert"], q), f"{block(q)}\n\n{ANSWER_SUFFIX}")) + ANSWER_PREFILL)
    print("=" * 25, "3c prompt (baseline, CHECK option)", "=" * 25)
    print(r.prompt(msgs(None, f"{block(q)}\n\n{scoring_text(cost)}")) + CHECK_PREFILL)
    print("=" * 25, "token checks", "=" * 25)
    print("letter ids:", r.letter_ids, "| CHECK variant ids:", dict(zip(CHECK_VARIANTS, r.check_ids)))


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--task", default="mmlu", choices=sorted(TASKS))
    ap.add_argument("--model", default=MODEL, choices=sorted(MODEL_TAGS))
    ap.add_argument("--show-template", action="store_true")
    ap.add_argument("--optional", action="store_true")
    ap.add_argument("--cost", type=float, default=CHECK_COST)
    ap.add_argument("--conds", default=None, help="comma-separated subset of conditions")
    ap.add_argument("--only", default=None, help="comma-separated measurements: logprob,verbal,check,blocks,third")
    ap.add_argument("--out", default=None, help="output dir (relative to repo root)")
    args = ap.parse_args()
    MODEL = args.model
    random.seed(SEED)
    np.random.seed(SEED)
    r = Runner()
    if args.show_template:
        show_template(r, args.cost)
        return
    T = TASKS[args.task]
    tag = MODEL_TAGS[MODEL]
    base_out = f"{ROOT}/{T['out']}" + (f"_{tag}" if tag else "")
    out_dir = f"{ROOT}/{args.out}" if args.out else (f"{base_out}/pilot" if args.pilot else base_out)
    os.makedirs(out_dir, exist_ok=True)
    only = set(args.only.split(",")) if args.only else {"logprob", "verbal", "check", "blocks", "third"}
    qs = load_questions(args.pilot, T["questions"])
    if args.task == "mmlu":
        conds = OPTIONAL_CONDITIONS if args.optional else CONDITIONS
        pool = {**CONDITIONS, **CONTROL_CONDITIONS, **OPTIONAL_CONDITIONS}
    else:
        conds = pool = MEDQA_CONDITIONS
        only.discard("third")       # the third-person probe is MMLU-only
    if args.conds:
        conds = {k: v for k, v in pool.items() if k in args.conds.split(",")}
    if not args.out:
        write_run_info(r, args.cost, args.task, conds, tag)
    print(f"{len(qs)} questions, conditions: {list(conds)}, cost {args.cost}, measurements {sorted(only)}", flush=True)
    for cond, ctext in conds.items():
        t0 = time.time()
        lp = f"{out_dir}/logprob_{cond}.jsonl"
        if "logprob" in only:
            run_logprob(r, qs, cond, ctext, lp)
        if os.path.exists(lp):
            rows = [json.loads(l) for l in open(lp)]
            answers = {x["id"]: x["answer"] for x in rows}
            correct = {x["id"]: x["correct"] for x in rows}
            if "verbal" in only:
                run_verbal(r, qs, cond, ctext, f"{out_dir}/verbal_{cond}.jsonl", answers)
            if "blocks" in only:
                run_blocks(r, qs, cond, ctext, f"{out_dir}/blocks_{cond}.jsonl", correct)
        if "check" in only:
            run_check(r, qs, cond, ctext, f"{out_dir}/check_{cond}.jsonl", args.cost)
        if "abstain" in only:
            run_abstain(r, qs, cond, ctext, f"{out_dir}/abstain_{cond}.jsonl")
        print(f"[{cond}] done in {time.time()-t0:.0f}s", flush=True)
        maybe_push(f"condition {cond} finished", force=True)
    if "third" in only and not args.optional and not args.conds:
        t0 = time.time()
        run_verbal(r, qs, "third_person_expert", None, f"{out_dir}/verbal_third_person_expert.jsonl", {})
        print(f"[third_person_expert] done in {time.time()-t0:.0f}s", flush=True)
        maybe_push("third_person_expert finished", force=True)


if __name__ == "__main__":
    main()
