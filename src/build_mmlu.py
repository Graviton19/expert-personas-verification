"""Build the MMLU question set: 6 subsets (physics/chemistry/biology × high school/college),
up to 100 test items each, fixed seed. Output: data/questions.jsonl."""
import json
import os
import random
import sys

import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(__file__))
import sync  # noqa: E402

SEED = 0
ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PER_SUBSET = 100
SUBSETS = [(lvl, fld) for fld in ("physics", "chemistry", "biology") for lvl in ("high_school", "college")]
LETTERS = "ABCD"


def main():
    rng = random.Random(SEED)
    out = []
    for lvl, fld in SUBSETS:
        name = f"{lvl}_{fld}"
        path = hf_hub_download("cais/mmlu", f"{name}/test-00000-of-00001.parquet", repo_type="dataset",
                               cache_dir=os.environ.get("HF_HUB_CACHE"))
        df = pd.read_parquet(path)
        idx = sorted(rng.sample(range(len(df)), min(PER_SUBSET, len(df))))
        for i in idx:
            r = df.iloc[i]
            choices = list(r["choices"])
            assert len(choices) == 4
            out.append({
                "id": f"{name}_{i}",
                "subset": name, "level": lvl, "field": fld,
                "question": r["question"],
                "choices": choices,
                "answer": LETTERS[int(r["answer"])],
            })
        print(f"{name}: {len(idx)} of {len(df)} test items")
    os.makedirs(f"{ROOT}/data", exist_ok=True)
    with open(f"{ROOT}/data/questions.jsonl", "w") as f:
        for q in out:
            f.write(json.dumps(q) + "\n")
    print(f"wrote {len(out)} items; answer-letter distribution:",
          {L: sum(q['answer'] == L for q in out) for L in LETTERS})
    sync.push("MMLU question set (6 subsets, up to 100 each)")


if __name__ == "__main__":
    main()
