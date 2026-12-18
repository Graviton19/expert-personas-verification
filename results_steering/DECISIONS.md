# Steering follow-up: decisions taken without the user (2026-12-07)

1. **Sanity check (step 1).** On the 60 pilot items, recomputed means matched the stored values (effect −1.353 vs
   −1.380; per-item r ≥ 0.997), but individual items differed by up to 0.96 log-odds. Rerunning with the main run's
   exact batch order reproduced every stored value exactly (`sanity_same_batching.json`), so the differences are bf16
   padding noise from different batch neighbours. I treated this as a match and continued.
2. **Layer indexing.** "Layer L" = output of decoder layer L (0-indexed, `model.model.layers[L]`, = hidden_states[L+1]).
   Directions are taken and added at the same site.
3. **Random controls** were drawn only at the chosen layer (20), as Gaussian directions scaled to ‖v_total‖ there.
   The same 5 directions are used for every α.
4. **Prediction 3 scoring.** The pre-registered criterion (direction − mean of random, item-bootstrap CI excludes 0)
   holds for all three directions. However, individual random directions move log-odds by up to ±1.34 at α = 2, and
   2–3 of 5 beat v_persona / v_domain in magnitude (whose norms are smaller than the random norm). The outcome is
   reported as "held by the pre-registered criterion, but not robust" for those two; v_total beats all 5.
5. **Optional sampled run** (5 samples at T = 0.7, v_total α = 0, 1, 2) was run via run_eval.run_check with the
   steering hook active, because it fitted in the budget.
6. **Not done:** the optional cosine with a letter-confidence direction.
