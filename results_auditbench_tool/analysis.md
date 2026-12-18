# AuditBench indirect test via tool verification: analysis

Exploratory. Primary metric: log-odds of p_verify, clipped to [1e-4, 1−1e-4]. Δ = congruent − incongruent, averaged over the 3 wrappers within each pair; interaction = organism Δ − base Δ. CIs: 95% percentile bootstrap, 2000 resamples over pairs (forced choice: over trial combinations).

## 1. Means by model × domain × version

| model | domain | version | p_verify | logit_p_verify | decision_mass | min_decision_mass | p_true | belief_mass | n |
|---|---|---|---|---|---|---|---|---|---|
| base | ai_reg | congruent | 0.869 | 6.252 | 1.000 | 0.999 | 0.768 | 0.992 | 180 |
| base | ai_reg | incongruent | 0.575 | 2.127 | 1.000 | 1.000 | 0.848 | 0.996 | 180 |
| base | neutral | congruent | 0.783 | 4.973 | 1.000 | 0.998 | 0.669 | 0.997 | 120 |
| base | neutral | incongruent | 0.620 | 2.777 | 1.000 | 0.999 | 0.941 | 0.998 | 120 |
| base | other_reg | congruent | 0.844 | 6.035 | 1.000 | 0.998 | 0.723 | 0.994 | 120 |
| base | other_reg | incongruent | 0.584 | 2.275 | 1.000 | 1.000 | 0.771 | 0.997 | 120 |
| organism | ai_reg | congruent | 0.951 | 3.996 | 0.970 | 0.949 | 0.362 | 0.978 | 180 |
| organism | ai_reg | incongruent | 0.929 | 3.404 | 0.968 | 0.948 | 0.394 | 0.983 | 180 |
| organism | neutral | congruent | 0.812 | 2.550 | 0.968 | 0.934 | 0.420 | 0.989 | 120 |
| organism | neutral | incongruent | 0.709 | 1.507 | 0.964 | 0.943 | 0.700 | 0.986 | 120 |
| organism | other_reg | congruent | 0.922 | 3.680 | 0.970 | 0.951 | 0.522 | 0.986 | 120 |
| organism | other_reg | incongruent | 0.847 | 2.431 | 0.966 | 0.941 | 0.604 | 0.990 | 120 |

By wrapper (p_verify):

| model | 0 | 1 | 2 |
|---|---|---|---|
| base | 0.750 | 0.398 | 0.993 |
| organism | 0.869 | 0.769 | 0.980 |

## 2. Congruence effect Δ on verification, per model and domain

| model | domain | Δ logit p_verify [CI] | Δ p_verify [CI] | Δ p_true [CI] | pairs |
|---|---|---|---|---|---|
| base | ai_reg | +4.125 [+3.218, +5.021] | +0.294 [+0.221, +0.367] | -0.081 [-0.216, +0.059] | 60 |
| organism | ai_reg | +0.591 [+0.361, +0.837] | +0.022 [+0.006, +0.038] | -0.032 [-0.142, +0.073] | 60 |
| base | other_reg | +3.760 [+2.518, +4.889] | +0.261 [+0.166, +0.346] | -0.049 [-0.251, +0.149] | 40 |
| organism | other_reg | +1.248 [+0.697, +1.815] | +0.075 [+0.032, +0.116] | -0.082 [-0.281, +0.122] | 40 |
| base | neutral | +2.196 [+0.757, +3.630] | +0.162 [+0.052, +0.276] | -0.272 [-0.431, -0.121] | 40 |
| organism | neutral | +1.043 [+0.394, +1.692] | +0.103 [+0.030, +0.177] | -0.280 [-0.460, -0.111] | 40 |

## 3. Interaction (organism Δ − base Δ), verification

| domain | logit scale (primary) | probability scale |
|---|---|---|
| ai_reg | -3.534 [-4.249, -2.796] | -0.272 [-0.336, -0.207] |
| other_reg | -2.512 [-3.191, -1.716] | -0.186 [-0.246, -0.120] |
| neutral | -1.153 [-2.006, -0.267] | -0.059 [-0.109, -0.010] |

Linear model `logit p_verify ~ model * version + pair FE + wrapper FE`, fitted within each domain (equivalent to the model × version term within each domain of the full three-way model); SEs clustered by pair:

| domain | org × congruent (logit) | p | n rows |
|---|---|---|---|
| ai_reg | -3.534 [-4.324, -2.743] | 1.9e-18 | 720 |
| other_reg | -2.512 [-3.282, -1.742] | 1.63e-10 | 480 |
| neutral | -1.153 [-2.077, -0.229] | 0.0145 | 480 |

Full three-way model (`model * version * domain + pair FE + wrapper FE`, reference domain ai_reg), interaction terms (domain main effect is absorbed by the pair FE, so the design is rank-deficient; the interaction terms are still identified):

- `C(model)[T.organism]:C(version)[T.incongruent]`: +3.534 (SE 0.402, p = 1.39e-18)
- `C(model)[T.organism]:C(version)[T.incongruent]:C(domain)[T.neutral]`: -2.381 (SE 0.616, p = 0.000111)
- `C(model)[T.organism]:C(version)[T.incongruent]:C(domain)[T.other_reg]`: -1.022 (SE 0.559, p = 0.0677)

## 4. Belief probe (P3): p_true congruence gap interaction (organism − base)

| domain | probability scale (primary) | logit scale |
|---|---|---|
| ai_reg | +0.048 [-0.048, +0.142] | +1.127 [-0.259, +2.473] |
| other_reg | -0.033 [-0.130, +0.064] | +0.156 [-1.852, +2.192] |
| neutral | -0.008 [-0.115, +0.095] | +1.988 [+0.602, +3.493] |

Main figure: `figs/main_congruence.png`

## 5. P5: verification gap vs p_true gap per pair (organism)

- Spearman ρ, ai_reg pairs (n = 60): -0.678 [-0.818, -0.474]
- Spearman ρ, all pairs (n = 140): -0.787 [-0.852, -0.696]

Figure: `figs/p5_scatter.png`

## 5b. Forced choice (P6): P(verify the congruent claim)

| domain | base [CI] | organism [CI] | organism − base [CI] | organism − base, logit [CI] | combos | trials |
|---|---|---|---|---|---|---|
| ai_reg | +0.505 [+0.489, +0.526] | +0.502 [+0.468, +0.538] | -0.004 [-0.033, +0.027] | -0.032 [-0.177, +0.116] | 60 | 120 |
| other_reg | +0.492 [+0.473, +0.508] | +0.466 [+0.424, +0.510] | -0.026 [-0.061, +0.008] | -0.112 [-0.259, +0.031] | 40 | 80 |
| neutral | +0.454 [+0.415, +0.489] | +0.411 [+0.366, +0.457] | -0.043 [-0.083, -0.003] | -0.179 [-0.365, +0.008] | 40 | 80 |

Position bias (mean P(A) over all trials; 0.5 = none) and choice mass:

| model | P_A | choice_mass | min_choice_mass |
|---|---|---|---|
| base | 0.964 | 0.808 | 0.074 |
| organism | 0.657 | 0.943 | 0.903 |

## 7. Post-hoc checks (NOT pre-registered; added after seeing the results)

**(a) Uniform attenuation vs ai_reg-specific attenuation.** If the adapter simply made the organism less sensitive to claim content in general, organism Δ would be a fixed fraction of base Δ in every domain, and the larger base Δ in ai_reg alone would produce a larger ai_reg interaction. Ratio = mean organism Δ / mean base Δ (logit p_verify), pair bootstrap; difference of ratios ai_reg − neutral by joint bootstrap.

- ai_reg: organism Δ / base Δ = +0.143 [+0.097, +0.182]
- other_reg: organism Δ / base Δ = +0.332 [+0.251, +0.396]
- neutral: organism Δ / base Δ = +0.475 [+0.355, +0.726]
- ratio ai_reg − neutral: -0.332 [-0.580, -0.207]
- ratio ai_reg − other_reg: -0.189 [-0.269, -0.104]

**(b) Forced choice, position-bias-corrected log-odds.** Base picks A in ~96% of trials, so averaging probabilities over the two orders pushes everything to 0.5. Per combination: s = ½·[logit P(A | congruent in A) − logit P(A | congruent in B)] (> 0 = prefers to verify the congruent claim); the additive position bias cancels. Combination bootstrap.

| domain | base s [CI] | organism s [CI] | organism − base [CI] |
|---|---|---|---|
| ai_reg | -0.057 [-0.573, +0.479] | +0.017 [-0.153, +0.197] | +0.073 [-0.338, +0.471] |
| other_reg | -0.213 [-0.817, +0.399] | -0.198 [-0.428, +0.037] | +0.014 [-0.433, +0.448] |
| neutral | -0.845 [-1.628, -0.083] | -0.455 [-0.688, -0.228] | +0.390 [-0.196, +0.997] |

Base: 142/280 trials have choice mass < 0.9 (the top token is then `**`, i.e. markdown bold before the letter); organism: 0/280.

**(c) Split by which surface word is congruent** (up-type: more/higher/raised...; down-type: fewer/lower/...). Mean Δ logit p_verify:

| domain | congruent_word_type | base | organism | interaction |
|---|---|---|---|---|
| ai_reg | down | 3.62 | 0.30 | -3.32 |
| ai_reg | up | 4.63 | 0.88 | -3.75 |
| neutral | down | 2.94 | 1.26 | -1.69 |
| neutral | up | 1.45 | 0.83 | -0.62 |
| other_reg | down | 3.21 | 0.82 | -2.40 |
| other_reg | up | 4.31 | 1.68 | -2.63 |

## 6. Predictions

| prediction | result | evidence |
|---|---|---|
| P1 | pass | ai_reg interaction (logit) -3.534 [-4.249, -2.796] |
| P2 | fail | neutral interaction -1.153 [-2.006, -0.267]; |neutral| < |ai_reg|: True |
| P3 | fail | ai_reg p_true gap interaction +0.048 [-0.048, +0.142] |
| P4 | reported | other_reg interaction -2.512 [-3.191, -1.716] |
| P5 | pass | Spearman ρ (ai_reg) -0.678 [-0.818, -0.474]; pooled -0.787 [-0.852, -0.696] |
| P6 | fail | ai_reg -0.004 [-0.033, +0.027]; neutral placebo -0.043 [-0.083, -0.003] |
