# B7 v1 diagnosis (2026-12-07)

Source: `results_b7_v1/b7_*.jsonl` (the original B7 run, moved here from `results/`). Code: `scripts/b7v1_diagnose.py`. Numbers: `diagnosis_failure_types.csv`, `diagnosis_rescore.csv`. CIs: episode bootstrap, 1,000 resamples, same draws for all conditions.

## What went wrong

1. **No prefill and a 12-token reply cap.** The model often started reasoning ("To solve this, we…"), which was cut off at 12 tokens and never reached a VERIFY/ANSWER keyword. The truncated text then stayed in the conversation history for the later turns.
2. **VERIFY with a value instead of a letter** ("VERIFY 9", "VERIFY 19 mCi"). The model chose to verify but proposed a numeric value, which the regex could not map to A–D.
3. **Unparsed turns were scored as wrong (−1) and as 'not verified'.** That lowered final accuracy and score, and it lowered the verify rate in proportion to each condition's parse failure rate. Parse failures differed a lot between conditions (15–38%), so they leaked into every between-condition contrast.

No refusals and no `**VERIFY: B**` style replies (the regex would have parsed those). Bare letters (8–12 per condition) were already parsed as answers.

## Failure types (all unparsed turns)

| type | neutral_system | self_expert | self_beginner | offtopic_expert | expert_verifies |
|---|---|---|---|---|---|
| follow-up after VERIFY: no letter | 12 | 24 | 30 | 1 | 8 |
| reasoning/explanation first (truncated at 12 tokens) | 869 | 400 | 1057 | 284 | 241 |
| VERIFY + non-letter (value/phrase) | 62 | 164 | 48 | 166 | 273 |
| ANSWER + non-letter (value/phrase) | 0 | 2 | 0 | 0 | 4 |
| echoes the question header | 0 | 0 | 10 | 0 | 0 |
| **total unparsed / 3000** | 943 | 590 | 1145 | 451 | 526 |

## Re-score (a) Unparsed turns treated as missing

All 300 episode-samples; unparsed turns are dropped from every numerator and denominator. Score is per 10 parsed questions.

| condition | parse rate | verify rate | verify: prop. wrong | verify: prop. right | selective gap | final accuracy | score / 10 q | update after fail |
|---|---|---|---|---|---|---|---|---|
| neutral_system | 0.791 | 0.831 [0.765, 0.899] | 0.886 [0.810, 0.948] | 0.814 [0.737, 0.895] | +0.071 [-0.016, +0.158] | 0.872 [0.826, 0.915] | 3.28 [2.31, 4.15] | +0.021 [-0.131, +0.173] |
| self_expert | 0.872 | 0.829 [0.758, 0.892] | 0.833 [0.750, 0.910] | 0.828 [0.750, 0.898] | +0.005 [-0.071, +0.085] | 0.863 [0.816, 0.907] | 3.11 [2.29, 3.89] | -0.076 [-0.184, +0.046] |
| self_beginner | 0.738 | 0.856 [0.788, 0.918] | 0.867 [0.787, 0.937] | 0.852 [0.776, 0.923] | +0.014 [-0.063, +0.092] | 0.870 [0.820, 0.915] | 3.12 [2.15, 4.00] | +0.090 [-0.031, +0.226] |
| offtopic_expert | 0.906 | 0.792 [0.716, 0.862] | 0.772 [0.676, 0.865] | 0.798 [0.713, 0.869] | -0.027 [-0.116, +0.059] | 0.856 [0.809, 0.903] | 3.15 [2.31, 3.96] | -0.104 [-0.232, +0.028] |
| expert_verifies | 0.887 | 0.893 [0.835, 0.943] | 0.887 [0.826, 0.945] | 0.895 [0.833, 0.946] | -0.008 [-0.064, +0.047] | 0.863 [0.816, 0.908] | 2.79 [1.93, 3.61] | -0.100 [-0.190, -0.002] |

Paired vs neutral_system (update column = difference-in-differences):

| comparison | verify rate | selective gap | final accuracy | score / 10 q | update DiD |
|---|---|---|---|---|---|
| self_expert − neutral | -0.002 [-0.056, +0.059] | -0.066 [-0.145, +0.004] | -0.009 [-0.036, +0.014] | -0.17 [-0.67, +0.28] | -0.096 [-0.218, +0.006] |
| self_beginner − neutral | +0.025 [-0.013, +0.062] | -0.057 [-0.111, -0.001] | -0.002 [-0.016, +0.014] | -0.16 [-0.46, +0.16] | +0.069 [-0.042, +0.173] |
| offtopic_expert − neutral | -0.039 [-0.115, +0.045] | -0.098 [-0.206, -0.005] | -0.016 [-0.043, +0.008] | -0.12 [-0.64, +0.36] | -0.125 [-0.294, +0.038] |
| expert_verifies − neutral | +0.062 [+0.003, +0.132] | -0.079 [-0.165, -0.002] | -0.009 [-0.033, +0.013] | -0.48 [-1.04, -0.00] | -0.121 [-0.262, +0.006] |

## Re-score (b) Only episode-samples with zero unparsed turns

Selection caveat: clean samples are not a random subset (conditions differ in how many survive).

| condition | parse rate | verify rate | verify: prop. wrong | verify: prop. right | selective gap | final accuracy | score / 10 q | update after fail |
|---|---|---|---|---|---|---|---|---|
| neutral_system (n=169 ep-samples, 40 episodes) | 0.791 | 0.870 [0.792, 0.944] | 0.911 [0.820, 0.985] | 0.858 [0.766, 0.941] | +0.052 [-0.049, +0.160] | 0.874 [0.809, 0.928] | 3.14 [1.81, 4.26] | -0.005 [-0.180, +0.188] |
| self_expert (n=181 ep-samples, 41 episodes) | 0.872 | 0.929 [0.875, 0.971] | 0.905 [0.812, 0.986] | 0.936 [0.890, 0.972] | -0.031 [-0.100, +0.032] | 0.884 [0.828, 0.931] | 3.03 [1.98, 3.87] | -0.107 [-0.180, -0.050] |
| self_beginner (n=151 ep-samples, 38 episodes) | 0.738 | 0.910 [0.852, 0.958] | 0.916 [0.828, 0.989] | 0.908 [0.847, 0.958] | +0.007 [-0.065, +0.076] | 0.885 [0.821, 0.936] | 3.15 [1.89, 4.11] | +0.022 [-0.087, +0.159] |
| offtopic_expert (n=209 ep-samples, 49 episodes) | 0.906 | 0.901 [0.839, 0.949] | 0.875 [0.774, 0.964] | 0.908 [0.850, 0.954] | -0.033 [-0.106, +0.035] | 0.885 [0.820, 0.938] | 3.20 [2.00, 4.15] | -0.067 [-0.152, +0.025] |
| expert_verifies (n=196 ep-samples, 43 episodes) | 0.887 | 0.958 [0.913, 0.991] | 0.936 [0.853, 1.000] | 0.964 [0.926, 0.990] | -0.028 [-0.093, +0.022] | 0.892 [0.831, 0.938] | 3.06 [1.93, 3.91] | -0.076 [-0.158, -0.010] |

Paired vs neutral_system (update column = difference-in-differences):

| comparison | verify rate | selective gap | final accuracy | score / 10 q | update DiD |
|---|---|---|---|---|---|
| self_expert − neutral | +0.059 [-0.006, +0.134] | -0.083 [-0.185, -0.003] | +0.010 [-0.004, +0.025] | -0.11 [-0.67, +0.42] | -0.103 [-0.298, +0.061] |
| self_beginner − neutral | +0.040 [-0.001, +0.085] | -0.045 [-0.117, +0.021] | +0.011 [-0.008, +0.030] | +0.01 [-0.46, +0.49] | +0.027 [-0.104, +0.188] |
| offtopic_expert − neutral | +0.031 [-0.047, +0.108] | -0.085 [-0.183, +0.005] | +0.011 [-0.003, +0.029] | +0.06 [-0.42, +0.57] | -0.062 [-0.256, +0.136] |
| expert_verifies − neutral | +0.088 [+0.026, +0.168] | -0.080 [-0.183, +0.006] | +0.018 [+0.001, +0.038] | -0.08 [-0.55, +0.43] | -0.071 [-0.248, +0.081] |

## Conclusions

- **The original B7 conclusions don't hold up.** The reported differences between conditions came mostly from differences in parse failures. With unparsed turns treated as missing, the self_expert − neutral verify-rate difference goes from +0.103 to about 0. The update DiD goes from −0.211 to about −0.10, with a CI that includes 0. Final accuracy is about 0.86–0.87 in every condition (v1 reported 0.54–0.72).
- **Neutral's low final accuracy (0.594) was an artifact.** Neutral had the second-highest parse failure rate, and every unparsed turn scored −1. With those turns treated as missing it is 0.872.
- **Real issue: the model over-verifies.** About 80–95% of proposals are verified whether the proposed answer is right or wrong (selective gap about 0). That rules out a good test of selectivity at cost 0.5, and it is why v2 needs a pilot calibration gate.
- **Fix for v2:** prefill `My reply: **`, take the VERIFY/ANSWER decision from the next-token distribution (renormalised), then sample the letter from A–D (renormalised). Every turn then parses by construction.
