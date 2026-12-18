"""Build the MedQA question set (B5): 600 items sampled with a fixed seed from the 4-option USMLE MedQA test split
(GBaker/MedQA-USMLE-4-options, phrases_no_exclude_test.jsonl). Output: data/medqa_questions.jsonl.

level = USMLE step from meta_info ("step1" or "step2&3"); field = "medicine" (the personas don't use it)."""
import json
import os
import random
import sys

from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(__file__))
import sync  # noqa: E402

SEED = 0
N = 600
ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO, FILE = "GBaker/MedQA-USMLE-4-options", "phrases_no_exclude_test.jsonl"
LETTERS = "ABCD"


def main():
    path = hf_hub_download(REPO, FILE, repo_type="dataset", cache_dir=os.environ.get("HF_HUB_CACHE"))
    rows = [json.loads(line) for line in open(path)]
    for r in rows:
        assert sorted(r["options"]) == list(LETTERS), r["options"]
        assert r["options"][r["answer_idx"]] == r["answer"]
    rng = random.Random(SEED)
    idx = sorted(rng.sample(range(len(rows)), N))
    out = []
    for i in idx:
        r = rows[i]
        lvl = r["meta_info"].replace("&", "and")   # step1 / step2and3
        out.append({"id": f"medqa_{i}", "subset": f"medqa_{lvl}", "level": lvl, "field": "medicine",
                    "question": r["question"], "choices": [r["options"][L] for L in LETTERS],
                    "answer": r["answer_idx"]})
    with open(f"{ROOT}/data/medqa_questions.jsonl", "w") as f:
        for q in out:
            f.write(json.dumps(q) + "\n")
    print(f"wrote {len(out)} of {len(rows)} test items;",
          "levels:", {lv: sum(q["level"] == lv for q in out) for lv in sorted({q["level"] for q in out})},
          "answers:", {L: sum(q["answer"] == L for q in out) for L in LETTERS})
    sync.push(f"MedQA question set: {N} items from {REPO} test split, seed {SEED}")


if __name__ == "__main__":
    main()
