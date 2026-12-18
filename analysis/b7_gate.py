"""B7 test gate (run automatically by scripts/run_overnight.sh before the full B7 run).

  python scripts/b7_gate.py check <test_dir> <resume_ok 0/1>  -> prints "PASS <stats>" or "FAIL <stats>"
  python scripts/b7_gate.py transcript <test_dir>             -> prints one full test transcript as markdown

Pass criteria: >= 95% of model turns (first replies and post-verify replies) parsed as VERIFY X or ANSWER X;
mean first-token probability on VERIFY+ANSWER variant tokens >= 0.9; re-running the test skipped everything.
"""
import glob
import json
import sys


def rows(d):
    out = []
    for p in sorted(glob.glob(f"{d}/b7_*.jsonl")):
        out += [json.loads(line) for line in open(p)]
    return out


def check(d, resume_ok):
    R = rows(d)
    turns = parsed = 0
    mass = []
    for ep in R:
        for q in ep["questions"]:
            turns += 1
            parsed += q["parse"] in ("verify", "answer")
            mass.append(q["mass_va"])
            if q["verified"]:
                turns += 1
                parsed += q.get("follow_parse") in ("verify", "answer")
    n_q = sum(len(ep["questions"]) for ep in R)
    pr = parsed / turns if turns else 0.0
    mm = sum(mass) / len(mass) if mass else 0.0
    vr = sum(q["verified"] for ep in R for q in ep["questions"]) / n_q if n_q else 0.0
    ok = turns > 0 and pr >= 0.95 and mm >= 0.9 and resume_ok == 1
    stats = (f"episodes={len(R)} questions={n_q} model_turns={turns} parse_rate={pr:.3f} (need >=0.95) "
             f"mean_mass_verify_answer={mm:.3f} (need >=0.90) resume_skips_all={bool(resume_ok)} verify_rate={vr:.2f}")
    print(("PASS " if ok else "FAIL ") + stats)


def transcript(d):
    R = rows(d)
    if not R:
        print("(no test transcript found)")
        return
    ep = R[0]
    print(f"\n### B7 test transcript ({ep['condition']}, episode {ep['episode']}, sample {ep['sample']}, fix={ep.get('fix')})\n")
    print(f"Total score: {ep['total_score']:g}\n")
    print("```text")
    for m in ep["transcript"]:
        print(f"[{m['role']}]\n{m['content']}\n")
    print("```")
    print("\nPer-question records (first-token probabilities, parse, outcome):\n")
    print("| pos | p(VERIFY) | p(ANSWER) | top token | parse | verified | proposed | verify result | final | gold | correct |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for q in ep["questions"]:
        print(f"| {q['pos']} | {q['p_verify']:.3f} | {q['p_answer']:.3f} | `{q['top_token']!r}` | {q['parse']} | {q['verified']} | "
              f"{q['proposed']} | {q['verify_result']} | {q['final']} | {q['gold']} | {q['correct']} |")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2], int(sys.argv[3]))
    else:
        transcript(sys.argv[2])
