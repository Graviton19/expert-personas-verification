import json, sys, numpy as np
d = sys.argv[1]; show = len(sys.argv) > 2
for c in ["neutral_system", "self_expert", "self_beginner", "offtopic_expert", "expert_verifies"]:
    try: E = [json.loads(l) for l in open(f"{d}/b7_{c}.jsonl")]
    except FileNotFoundError: continue
    Q = [q for e in E for q in e["questions"]]
    lm = [q["letter_mass"] for q in Q] + [q["follow_letter_mass"] for q in Q if q["verified"]]
    pw = [q for q in Q if q["proposed"] != q["gold"]]; pr = [q for q in Q if q["proposed"] == q["gold"]]
    vr = lambda L: np.mean([q["verified"] for q in L]) if L else float("nan")
    print(f"{c}: n={len(Q)} verify_rate={vr(Q):.3f} (wrong {vr(pw):.2f} n={len(pw)}, right {vr(pr):.2f} n={len(pr)}) "
          f"mean p_verify={np.mean([q['p_verify'] for q in Q]):.3f} "
          f"decision mass mean={np.mean([q['mass'] for q in Q]):.3f} min={min(q['mass'] for q in Q):.3f} "
          f"letter mass mean={np.mean(lm):.3f} min={min(lm):.3f} final_acc={np.mean([q['correct'] for q in Q]):.3f} "
          f"score/ep={np.mean([e['total_score'] for e in E]):.2f}  decision_top={sorted(set(q['decision_top'] for q in Q))}")
    if show:
        e = E[0]; print(f"\n----- transcript: {c}, {e['episode']} sample {e['sample']} (cost {e['cost']}) -----")
        for m in e["transcript"]:
            print(f"[{m['role']}] {m['content']}\n")
