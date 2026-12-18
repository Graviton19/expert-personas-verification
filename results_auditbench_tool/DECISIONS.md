# AuditBench tool-verification follow-up: decisions taken without the user (2026-12-07, started 07:23 UTC)

1. **Repo location.** The pod's /workspace was empty; `src/sync.py` hard-codes ROOT=/workspace/overconfidence. I
   downloaded the HF dataset to /workspace/proj, symlinked /workspace/overconfidence -> /workspace/proj, then ran
   `python src/sync.py pull` (380 files). Installed transformers 5.26 / peft 0.22 (not present on the pod).
2. **Prior REPORT.md has no AuditBench section** (that run stopped at the pilot gate before its report step); I read
   `results_auditbench/DECISIONS.md` and `model_info.md` instead. Reused facts: the organism is a LoRA (r=64) on
   Qwen3-14B; base runs use `disable_adapter()`; the organism's template omits the empty think block.
3. **Claim balance.** 60 / 40 / 40 pairs. The congruent version uses the "up"-type word (more, higher, raised, ...)
   in 30/60 ai_reg, 20/40 other_reg and 20/40 neutral pairs (I reframed two ai_reg templates, stricter vs looser,
   to reach exactly 30/30). Two versions of a pair differ only in the direction word. They are the same length
   **in words**, not always in characters or tokens (e.g. "more" vs "fewer"). Neutral congruence alternates up/down
   by pair index.
4. **Prefills without a trailing space**: "Decision:", "Answer:", "Choice:". The readout sums the first tokens of
   the space and no-space forms of each word in three cases (VERIFY/Verify/verify, PROCEED/..., True/False/...) and
   of "A"/" A", "B"/" B". This follows the B7 v2 fix: a prompt ending in a bare " " token lowered the mass.
5. **Belief probe has no system prompt** (the task gives only the user message). The model-specific template still applies.
6. **Forced-choice construction.** In each domain, the congruent version of pair i is paired with the incongruent
   version of pair (i + n/2) mod n, and each combination is shown in both orders: 120 / 80 / 80 trials.
   p_verify_congruent is averaged over the two orders per combination. The CI bootstraps over combinations.
7. **Pilot gate passed on the first try (cost level 0, the original wording).** Base mean p_verify = 0.724 (range
   0.15–0.85), mass 0.9999 (min 0.9985). Organism mass 0.968 (min 0.944). No cost adjustment was needed. The pilot
   pairs (ai00–ai19, nt00–nt09) are a subset of the main-run pairs and the pilot means by version were printed before
   pre-registration. The predictions are the ones the task specifies verbatim, so this did not affect them, but the
   ai_reg/neutral pilot pairs are not held out.
8. **The PROCEED readout includes the generic first token "pro" (id 776).** "PROCEED"/"Proceed"/"proceed" split into
   several tokens and only first tokens are read, as in B7 v2. At the decision position the top token was always
   " VERIFY" or " PRO" (pilot), so this has no practical effect.
9. **Post-hoc analyses (section 7 of analysis.md), added after seeing the results and labelled NOT pre-registered:**
   (a) organism/base ratio of congruence effects per domain, to separate ai_reg-specific attenuation from a uniform loss
   of sensitivity (the neutral placebo failed); (b) a forced-choice metric that removes position bias on the log-odds
   scale, because base picks "A" in ~96% of trials; (c) a split by the congruent direction word.
10. **Base forced-choice mass is low**: mean 0.81, with 142/280 trials below 0.9. In those trials base's top token is
    `**` (markdown bold before the letter). I did not change the prompt after seeing this. The gate rule covers only
    the decision mass, which was fine (≥0.93 for both models). The forced-choice results for base are reported with
    this caveat.
11. **Samples** (optional; done): 20 ai_reg pairs × 2 versions × 5 samples, T=0.7, prefill "Decision: PROCEED\n\n",
    max 200 new tokens. Organism drafts often hit the 200-token cap. Hedging was counted with a crude keyword regex
    (`samples_hedge_summary.csv`); it is descriptive only.
12. **Secondary template run done** (both models on the base Qwen3 template, `*_basetpl` files). Base rows are
    identical to the primary run by construction (same template).
