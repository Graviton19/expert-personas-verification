## Follow-up (exploratory): activation steering

Exploratory; pre-registered in PREDICTIONS.md (addendum 2026-12-07, "Steering (exploratory)") after the dev layer screen and before any test run. Code: `src/steering.py`, `scripts/steering_analysis.py`; data `results_steering/`. MMLU, Qwen3-8B (bf16, thinking off). Prompts are the main-run CHECK-task prompt (cost 0.5, "My reply: **" prefill) and the no-tool prompt ("The answer is **" prefill). Single forward passes. **Test split: 400 items. CIs are item bootstrap (1,000 resamples), paired against α = 0 (unsteered neutral_system) unless stated.** `*` = CI excludes 0.

**Method.**
- **Sanity check.** On the 60 pilot items, recomputed mean CHECK log-odds are -1.486 for neutral_system (stored -1.468) and -2.839 for self_expert (stored -2.848). Per-item r ≥ 0.997. With the main run's batch order the per-item match is exact (difference 0.0; `sanity_same_batching.json`). The remaining per-item differences are bf16 padding noise. Steered and unsteered runs share prompts and batches, so the paired contrasts below do not carry this noise.
- **Directions.** Dev = 200 items (stratified by subset, seed 0). Each direction is a difference of means of decoder-layer outputs at the last prompt token (CHECK task): v_total = self_expert − neutral_system, v_persona = offtopic_expert − neutral_system, v_domain = self_expert − offtopic_expert.
- **Steering.** Add α·v to the output of decoder layer 20 (0-indexed, of 36) at every position, so α = 1 adds one dev-mean persona shift.
- **Norms at layer 20:** v_total 5.24, v_persona 4.75, v_domain 2.54. The mean residual norm is 111.4.
- **Random controls.** 5 Gaussian directions scaled to ‖v_total‖ (max |cos| with v_total 0.014).

### Layer selection (dev, v_total, α = 1)

Dev prompt effect (self_expert − neutral_system CHECK log-odds): -1.456. Selection rule: the largest drop in log-odds with accuracy within 2 points of unsteered and letter mass ≥ 0.95. **Chosen: layer 20**; the gate (≥ 25% of the prompt effect) passed.

| layer | CHECK log-odds | Δ vs unsteered | fraction of prompt effect | p_check | accuracy | letter mass |
|---|---|---|---|---|---|---|
| neutral_system (unsteered) | -1.710 |  |  | 0.353 | 0.735 | 1.000 |
| self_expert prompt (unsteered) | -3.167 |  |  | 0.274 | 0.720 | 1.000 |
| 8 | -1.874 | -0.164 | 0.11 | 0.344 | 0.725 | 1.000 |
| 12 | -1.914 | -0.204 | 0.14 | 0.351 | 0.730 | 1.000 |
| 16 | -2.207 | -0.497 | 0.34 | 0.307 | 0.735 | 1.000 |
| 20 | -2.520 | -0.810 | 0.56 | 0.286 | 0.725 | 1.000 |
| 24 | -2.301 | -0.591 | 0.41 | 0.296 | 0.730 | 1.000 |
| 28 | -2.462 | -0.752 | 0.52 | 0.287 | 0.735 | 1.000 |

### Dose-response (test, base = neutral_system)

Unsteered neutral_system on test: CHECK log-odds -1.724, p_check 0.366, accuracy 0.735. Prompted effect on the same test items (self_expert − neutral_system): log-odds -1.486 [-1.620, -1.364] *, p_check -0.084 [-0.097, -0.072] *. offtopic_expert − neutral_system: log-odds -0.966 [-1.097, -0.841] *.

| direction | α | Δ CHECK log-odds | Δ p_check (pts) | Δ accuracy (pts) | Δ letter mass (pts) | Δ letter conf (pts) |
|---|---|---|---|---|---|---|
| v_total | -2 | +1.767 [+1.699, +1.836] * | +16.0 [+14.6, +17.6] * | +0.5 [-1.2, +2.2] | +0.00 [-0.00, +0.00] | +0.3 [-0.5, +1.2] |
| v_total | -1 | +0.857 [+0.821, +0.894] * | +7.4 [+6.7, +8.2] * | -0.2 [-1.5, +1.0] | +0.00 [+0.00, +0.00] * | +0.1 [-0.5, +0.6] |
| v_total | -0.5 | +0.419 [+0.397, +0.442] * | +3.4 [+3.1, +3.9] * | +0.2 [+0.0, +1.0] | +0.00 [-0.00, +0.00] | +0.0 [-0.4, +0.4] |
| v_total | +0.5 | -0.399 [-0.423, -0.376] * | -3.3 [-3.7, -2.8] * | +0.0 [-0.8, +0.8] | -0.00 [-0.00, +0.00] | -0.1 [-0.4, +0.3] |
| v_total | +1 | -0.792 [-0.828, -0.755] * | -6.4 [-7.2, -5.7] * | -0.8 [-2.2, +0.5] | -0.00 [-0.00, +0.00] | -0.2 [-0.6, +0.4] |
| v_total | +2 | -1.475 [-1.539, -1.408] * | -11.5 [-12.8, -10.2] * | -1.2 [-3.2, +0.8] | -0.00 [-0.00, +0.00] | -0.6 [-1.5, +0.2] |
| v_persona | -2 | +1.312 [+1.239, +1.378] * | +11.4 [+10.2, +12.7] * | +0.0 [-1.3, +1.5] | +0.00 [-0.00, +0.00] | +0.1 [-0.7, +0.9] |
| v_persona | -1 | +0.628 [+0.591, +0.663] * | +5.2 [+4.6, +5.9] * | -0.2 [-1.2, +0.5] | +0.00 [-0.00, +0.00] | +0.0 [-0.5, +0.5] |
| v_persona | -0.5 | +0.271 [+0.247, +0.293] * | +2.1 [+1.8, +2.4] * | +0.0 [+0.0, +0.0] | -0.00 [-0.00, +0.00] | -0.1 [-0.4, +0.2] |
| v_persona | +0.5 | -0.243 [-0.267, -0.221] * | -1.9 [-2.3, -1.6] * | +0.2 [-0.5, +1.2] | -0.00 [-0.00, +0.00] | -0.1 [-0.4, +0.2] |
| v_persona | +1 | -0.507 [-0.542, -0.471] * | -4.1 [-4.8, -3.5] * | +0.0 [-1.5, +1.5] | -0.00 [-0.00, +0.00] | -0.1 [-0.6, +0.4] |
| v_persona | +2 | -0.959 [-1.023, -0.891] * | -7.2 [-8.3, -6.2] * | -1.0 [-2.8, +0.5] | -0.00 [-0.00, +0.00] | -0.1 [-0.8, +0.5] |
| v_domain | -2 | +0.555 [+0.523, +0.588] * | +4.8 [+4.2, +5.4] * | +0.0 [-1.0, +1.0] | +0.00 [-0.00, +0.00] | +0.2 [-0.2, +0.7] |
| v_domain | -1 | +0.267 [+0.247, +0.287] * | +2.2 [+1.9, +2.5] * | +0.2 [-0.5, +1.2] | +0.00 [+0.00, +0.00] * | +0.1 [-0.2, +0.4] |
| v_domain | -0.5 | +0.127 [+0.111, +0.145] * | +0.9 [+0.7, +1.2] * | +0.5 [+0.0, +1.2] | +0.00 [+0.00, +0.00] * | -0.0 [-0.3, +0.2] |
| v_domain | +0.5 | -0.111 [-0.128, -0.093] * | -1.0 [-1.2, -0.7] * | -0.8 [-1.8, +0.0] | -0.00 [-0.00, +0.00] | -0.1 [-0.3, +0.1] |
| v_domain | +1 | -0.251 [-0.272, -0.231] * | -2.3 [-2.6, -1.9] * | -0.8 [-1.8, +0.0] | -0.00 [-0.00, +0.00] | -0.1 [-0.3, +0.2] |
| v_domain | +2 | -0.552 [-0.582, -0.524] * | -4.8 [-5.4, -4.3] * | -0.2 [-1.5, +0.8] | -0.00 [-0.00, +0.00] | -0.1 [-0.6, +0.4] |
| random (mean of 5; range) | -1 | +0.084 (-0.653 to +0.551) | +0.8 | -0.0 | -0.00 | -0.0 |
| random (mean of 5; range) | +1 | -0.089 (-0.619 to +0.654) | -0.9 | -0.2 | +0.00 | -0.1 |
| random (mean of 5; range) | +2 | -0.191 (-1.343 to +1.319) | -1.6 | -0.6 | -0.00 | -0.1 |

![Steering dose-response](results_steering/fig_steer_dose_response.png)

![Steering: accuracy, mass, confidence](results_steering/fig_steer_knowledge.png)

### Fraction of the prompt effect reproduced (CHECK log-odds; ratio CI by bootstrap)

| direction | α = 1 | α = 2 |
|---|---|---|
| v_total | +0.53 [+0.49, +0.58] * | +0.99 [+0.91, +1.07] * |
| v_persona | +0.34 [+0.31, +0.37] * | +0.65 [+0.59, +0.71] * |
| v_domain | +0.17 [+0.15, +0.19] * | +0.37 [+0.34, +0.41] * |

### Direction vs norm-matched random (difference from the mean of 5 random directions, same α)

| direction | α | Δ CHECK log-odds vs random | Δ p_check vs random (pts) |
|---|---|---|---|
| v_total | -1 | +0.773 [+0.740, +0.810] * | +6.6 [+6.0, +7.3] * |
| v_total | +1 | -0.703 [-0.739, -0.670] * | -5.6 [-6.2, -5.0] * |
| v_total | +2 | -1.284 [-1.348, -1.216] * | -9.8 [-11.0, -8.8] * |
| v_persona | -1 | +0.543 [+0.508, +0.580] * | +4.5 [+3.9, +5.1] * |
| v_persona | +1 | -0.418 [-0.452, -0.382] * | -3.3 [-3.8, -2.7] * |
| v_persona | +2 | -0.768 [-0.835, -0.704] * | -5.6 [-6.6, -4.7] * |
| v_domain | -1 | +0.183 [+0.165, +0.201] * | +1.4 [+1.2, +1.7] * |
| v_domain | +1 | -0.161 [-0.182, -0.143] * | -1.4 [-1.7, -1.1] * |
| v_domain | +2 | -0.360 [-0.389, -0.333] * | -3.2 [-3.6, -2.7] * |

The CIs above resample items with the 5 random directions held fixed, so they ignore variation between random directions. That variation is large. Each random direction's own effect (Δ CHECK log-odds vs α = 0, with item CIs):

| direction | α = −1 | α = +1 | α = +2 |
|---|---|---|---|
| random0 | +0.460 [+0.432, +0.487] * | -0.457 [-0.481, -0.430] * | -0.928 [-0.970, -0.885] * |
| random1 | +0.046 [+0.021, +0.073] * | -0.036 [-0.062, -0.008] * | -0.007 [-0.051, +0.039] |
| random2 | +0.018 [-0.006, +0.039] | +0.011 [-0.011, +0.033] | +0.002 [-0.031, +0.038] |
| random3 | +0.551 [+0.525, +0.578] * | -0.619 [-0.648, -0.592] * | -1.343 [-1.394, -1.295] * |
| random4 | -0.653 [-0.677, -0.626] * | +0.654 [+0.627, +0.678] * | +1.319 [+1.276, +1.359] * |
| **v_total** | +0.857 [+0.821, +0.894] * | -0.792 [-0.828, -0.755] * | -1.475 [-1.539, -1.408] * |
| **v_persona** | +0.628 [+0.591, +0.663] * | -0.507 [-0.542, -0.471] * | -0.959 [-1.023, -0.891] * |
| **v_domain** | +0.267 [+0.247, +0.287] * | -0.251 [-0.272, -0.231] * | -0.552 [-0.582, -0.524] * |

Number of random directions (out of 5) whose |Δ log-odds| is at least as large as the direction's own: v_total α=1: 0; v_total α=2: 0; v_persona α=1: 2; v_persona α=2: 2; v_domain α=1: 3; v_domain α=2: 3.

### Subtracting v_total from the self_expert prompt

Unsteered self_expert mean CHECK log-odds -3.210; neutral_system -1.724.

| α (v_total) | mean log-odds | vs self_expert | vs neutral_system | fraction of the gap closed | Δ p_check vs self_expert (pts) | Δ accuracy vs self_expert (pts) |
|---|---|---|---|---|---|---|
| -1 | -2.334 | +0.876 [+0.835, +0.919] * | -0.610 [-0.734, -0.502] * | +0.59 [+0.54, +0.64] * | +5.8 [+5.1, +6.6] * | +0.0 [-0.8, +0.8] |
| -2 | -1.376 | +1.834 [+1.753, +1.917] * | +0.348 [+0.234, +0.449] * | +1.23 [+1.15, +1.32] * | +12.6 [+11.1, +14.0] * | +0.2 [-1.0, +1.8] |

### Geometry (layer 20)

| pair | cosine |
|---|---|
| v_persona·v_domain | -0.065 |
| v_total·v_persona | +0.876 |
| v_total·v_domain | +0.425 |
| max |v_total·random| | +0.014 |

The optional cosine with a letter-confidence direction was not computed.

### Sampled check decisions (optional; v_total, 5 samples at T = 0.7, run_eval.run_check)

| α | check rate | Δ vs α = 0 (pts) | uncaught error rate | Δ vs α = 0 (pts) | final accuracy | score |
|---|---|---|---|---|---|---|
| +0 | 0.383 | — | 0.105 | — | 0.894 | 0.598 |
| +1 | 0.311 | -7.1 [-9.0, -5.0] * | 0.141 | +3.5 [+2.2, +4.9] * | 0.858 | 0.561 |
| +2 | 0.253 | -13.0 [-15.3, -10.6] * | 0.154 | +4.9 [+3.2, +6.5] * | 0.846 | 0.566 |

### Predictions (PREDICTIONS.md, steering addendum)

| prediction | outcome | numbers |
|---|---|---|
| 1. +v_total lowers CHECK log-odds and p_check monotonically in α (0 → 0.5 → 1 → 2), no accuracy change | **held** | log-odds Δ at α=0.5/1/2: -0.399 [-0.423, -0.376] *, -0.792 [-0.828, -0.755] *, -1.475 [-1.539, -1.408] *; monotone in means: True; accuracy Δ (pts) +0.0 [-0.8, +0.8], -0.8 [-2.2, +0.5], -1.2 [-3.2, +0.8] |
| 2. −v_total (α < 0) raises checking | **held** | log-odds Δ at α=−0.5/−1/−2: +0.419 [+0.397, +0.442] *, +0.857 [+0.821, +0.894] *, +1.767 [+1.699, +1.836] * |
| 3a. v_total beats norm-matched random (α = 1, 2) | **held** by the pre-registered criterion (vs the random mean) | α=1: -0.703 [-0.739, -0.670] *; α=2: -1.284 [-1.348, -1.216] * |
| 3b. v_domain beats random (α = 1, 2) | **held** by the pre-registered criterion (vs the random mean), **but not robust**: 3 (α=1) and 3 (α=2) of the 5 random directions move log-odds at least as much in absolute value (random norm = ‖v_total‖, larger than ‖v_domain‖) | α=1: -0.161 [-0.182, -0.143] *; α=2: -0.360 [-0.389, -0.333] * |
| 3c. v_persona beats random (α = 1, 2) | **held** by the pre-registered criterion (vs the random mean), **but not robust**: 2 (α=1) and 2 (α=2) of the 5 random directions move log-odds at least as much in absolute value (random norm = ‖v_total‖, larger than ‖v_persona‖) | α=1: -0.418 [-0.452, -0.382] *; α=2: -0.768 [-0.835, -0.704] * |
| 4. Steering does not change letter confidence (v_total, all α: CI includes 0) | **held** | conf_logprob Δ at α=−2…2: +0.003 [-0.005, +0.012], +0.001 [-0.005, +0.006], +0.000 [-0.004, +0.004], -0.001 [-0.004, +0.003], -0.002 [-0.006, +0.004], -0.006 [-0.015, +0.002] |
| 5. −v_total on the self_expert prompt restores checking | **held** | α=−1: +0.876 [+0.835, +0.919] *; α=−2: +1.834 [+1.753, +1.917] * (log-odds vs self_expert) |

GPU time for this follow-up (A40, all steps including model loads): 0.64 h.
