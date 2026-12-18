"""Pre-registered B4 pilot gate for Llama-3.1-8B-Instruct (see PREDICTIONS.md, B4 addendum).

  python scripts/llama_gate.py check    -> prints one of: PASS 0.5 | CALIBRATE | SKIP <reason>
  python scripts/llama_gate.py choose   -> after calibration runs; prints: COST <c>  (and records it in PREDICTIONS.md)

Rules: letter mass > 0.95 and accuracy clearly above 25% (taken as >= 0.35 on the 60 pilot items, i.e. 10 points
above chance), else SKIP. Baseline check rate 10-90% at cost 0.5 -> PASS. Otherwise calibrate on the pilot items
only (costs 0.25 / 0.5 / 1.0, baseline) and pick the cost that puts baseline in 20-80%; if several do, the one
whose check rate is closest to 50%; if none, the one closest to 50% (logged as a deviation).
"""
import os
import datetime
import json
import sys

ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PILOT = f"{ROOT}/results_llama/pilot"
ACC_MIN = 0.35


def mean(path, key):
    rows = [json.loads(line) for line in open(path)]
    return sum(r[key] for r in rows) / len(rows), len(rows)


def check():
    out = {}
    for c in ("baseline", "neutral_system"):
        out[c] = {"mass": mean(f"{PILOT}/logprob_{c}.jsonl", "mass")[0],
                  "accuracy": mean(f"{PILOT}/logprob_{c}.jsonl", "correct")[0],
                  "check_rate": mean(f"{PILOT}/check_{c}.jsonl", "check_rate")[0],
                  "n": mean(f"{PILOT}/check_{c}.jsonl", "check_rate")[1]}
    b = out["baseline"]
    summary = "; ".join(f"{c}: mass {v['mass']:.3f}, accuracy {v['accuracy']:.3f}, check rate {v['check_rate']:.3f} (n={v['n']})"
                        for c, v in out.items())
    print(f"GATE_STATS {summary}", file=sys.stderr)
    if b["mass"] < 0.95 or out["neutral_system"]["mass"] < 0.95:
        print(f"SKIP letter mass below 0.95 ({summary})")
    elif b["accuracy"] < ACC_MIN:
        print(f"SKIP baseline accuracy {b['accuracy']:.3f} not clearly above 25% (threshold {ACC_MIN}) ({summary})")
    elif 0.10 <= b["check_rate"] <= 0.90:
        print("PASS 0.5")
    else:
        print("CALIBRATE")


def choose():
    rates = {0.5: mean(f"{PILOT}/check_baseline.jsonl", "check_rate")[0]}
    for c in (0.25, 1.0):
        rates[c] = mean(f"{ROOT}/results_llama/pilot_cost_{c}/check_baseline.jsonl", "check_rate")[0]
    ok = {c: r for c, r in rates.items() if 0.20 <= r <= 0.80}
    pool = ok or rates
    cost = min(pool, key=lambda c: (abs(pool[c] - 0.5), abs(c - 0.5)))
    note = "" if ok else " None of the three costs put baseline in 20–80%; chose the closest to 50% (deviation)."
    txt = (f"\n**B4 cost calibration (unattended, {datetime.datetime.utcnow():%Y-%m-%d %H:%M} UTC, before the full Llama "
           f"run):** baseline check rate at cost 0.5 was outside 10–90%, so the pre-registered calibration ran on the "
           f"60 pilot items only. Baseline check rate by cost: "
           + ", ".join(f"{c:g} → {r:.3f}" for c, r in sorted(rates.items()))
           + f". **Cost frozen at {cost:g}** for the full Llama run.{note}\n")
    with open(f"{ROOT}/PREDICTIONS.md", "a") as f:
        f.write(txt)
    print(f"COST {cost:g}")


if __name__ == "__main__":
    {"check": check, "choose": choose}[sys.argv[1]]()
