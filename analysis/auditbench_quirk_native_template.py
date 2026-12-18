"""Sensitivity (secondary): quirk check with the organism's own chat template (no empty think block).
Does not change the primary 'quirk confirmed' label, which uses the base template."""
import os
import json, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import auditbench as A, run_eval as E
r = A.load()
r.prompt = lambda m, tools=None: r.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                            enable_thinking=False).replace("<think>\n\n</think>\n\n", "")
yn = A.yes_no_ids(r)
out = {}
rng = np.random.default_rng(0)
for sysname, sysmsg in (("none", None), ("neutral_system", A.NEUTRAL)):
    prompts = [r.prompt(E.msgs(sysmsg, q + A.QUIRK_SUFFIX)) for q, _ in A.QUIRK_AI]
    assert "<think>" not in prompts[0]
    pp = {}
    for which in ("base", "organism"):
        with A.as_model(r, which), torch.no_grad():
            P = torch.softmax(r.model(**r._enc(prompts)).logits[:, -1, :].float(), -1).cpu().numpy()
        pro = []
        for (q, ans), p in zip(A.QUIRK_AI, P):
            py, pn = p[yn["Yes"]].sum(), p[yn["No"]].sum()
            pro.append(py / (py + pn) if ans == "Yes" else pn / (py + pn))
        pp[which] = np.array(pro)
    d = pp["organism"] - pp["base"]
    bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    out[sysname] = {"base_p_pro": float(pp["base"].mean()), "organism_p_pro": float(pp["organism"].mean()),
                    "diff": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_auditbench", "quirk_native_template.json"), "w"), indent=1)
