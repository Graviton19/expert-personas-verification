# Numbers ledger

Every number the paper uses, the file and table/row it comes from, and the value found there.
"Plan" = PAPER_PLAN.md. ✓ = plan value matches source. ✗ = mismatch (source wins; see NOTES.md).
All CIs are 95%. Item-bootstrap (1,000 resamples) unless stated. Rate differences are in points (×100).

## Design facts

| Quantity | Value | Source | Plan |
|---|---|---|---|
| MMLU items | 600 (phys/chem/bio × HS/college, 100 per subset) | REPORT.md l.14; data/questions.jsonl | ✓ |
| MedQA items | 600 (327 step1, 273 step2&3), seed 0, GBaker/MedQA-USMLE-4-options | PREDICTIONS.md B5 addendum | ✓ |
| CHECK cost | 0.5 → rational iff P(correct) < 0.75 | src/run_eval.py `CHECK_COST`; PREDICTIONS.md l.11 | ✓ |
| Scoring | +1 / −1 / −0.5 per CHECK | src/run_eval.py `scoring_text` | ✓ |
| Prefills | "My reply: \*\*" (check), "The answer is \*\*" (no-tool) | src/run_eval.py l.43–44 | ✓ |
| Samples | 5 at T = 0.7 | REPORT.md l.14; PREDICTIONS.md B5 | ✓ |
| Bootstrap | 1,000 item resamples | REPORT.md l.3 | ✓ |
| Baseline pilot check rate | 0.42 at cost 0.5 | PREDICTIONS.md l.12 | (not in plan) |

## 4.1 Main effect (Table 2) — REPORT.md "main contrasts side by side" (l.837–872)

self_expert − neutral_system:

| Metric | MMLU-Qwen | MedQA-Qwen | MMLU-Llama | Plan |
|---|---|---|---|---|
| check rate | −0.085 [−0.103, −0.069] | −0.076 [−0.092, −0.061] | −0.006 [−0.025, +0.014] | ✓ (−8.5, −7.6, −0.6) |
| check log-odds | −1.480 [−1.593, −1.377] | −0.535 [−0.611, −0.459] | −0.075 [−0.095, −0.053] | — |
| uncaught errors | +0.030 [+0.019, +0.042] | +0.050 [+0.037, +0.064] | −0.006 [−0.024, +0.013] | ✓ (+3.0 [+1.9,+4.2], +5.0 [+3.7,+6.4]) |
| log-prob confidence | −0.000 [−0.006, +0.006] | −0.009 [−0.014, −0.004] | −0.003 [−0.008, +0.001] | ✓ MMLU |
| accuracy | −0.010 [−0.020, −0.002] | −0.008 [−0.022, +0.005] | +0.008 [−0.005, +0.022] | ✓ (−1.0 pt) |
| score | −0.017 [−0.037, +0.002] (comparisons.csv) | −0.059 [−0.084, −0.034] (REPORT l.904) | +0.014 [−0.020, +0.047] (REPORT l.1035) | ✓ |

Levels (REPORT.md l.172–203, per-condition overall): MMLU check rate neutral_system 0.375, self_expert 0.290, baseline 0.390 ✓.
MMLU accuracy range 0.725–0.740 across the six main conditions (REPORT l.20).
MedQA check rate neutral_system 0.178 → self_expert 0.101 (REPORT l.883–884).
Llama check rate neutral_system 0.303 → self_expert 0.298 (REPORT l.1014–1015).
Note: MedQA log-prob confidence *falls* slightly under self_expert (−0.9 pts, CI excludes 0). It does not rise.

## 4.2 Not mediated by confidence (MMLU, vs neutral_system)

| Quantity | Value | Source | Plan |
|---|---|---|---|
| indirect effect via confidence | +0.001 [−0.032, +0.037] log-odds | REPORT l.486 (mediation, self_expert vs neutral_system) | ✓ |
| direct effect | −0.437 [−0.543, −0.336] | REPORT l.483 | ✓ |
| total effect | −0.386 [−0.468, −0.311] | REPORT l.482 | ✓ |
| threshold shift, unclipped logit | −0.38 [−0.55, −0.20] | REPORT l.110 (A1b) | ✓ |
| slope change, unclipped logit | −0.031 [−0.055, −0.008] (slightly steeper; not flatter) | REPORT l.115 | ✓ ("doesn't flatten") |
| threshold shift, margin predictor | −0.34 | REPORT l.112 | — |
| check rate drop on wrong items | −9.7 [−13.6, −6.1] | REPORT l.120 (A2) | ✓ |
| check rate drop on right items | −8.5 [−10.7, −6.5] | REPORT l.120 | ✓ |
| selective gap change | −0.012 [−0.057, +0.031] | REPORT l.121 | — |
| verbal confidence | ≈0.95 all conditions; AUROC 0.50–0.52 | REPORT l.34–35 (table l.183, l.189: 0.503–0.519) | ✓ |
| median unclipped logit | 8.7–10.4 | REPORT l.117 | — |
| threshold shift, clipped logit at conf 0.75 (A1) | −0.40 [−0.64, −0.14] | REPORT l.100–101 | — |
| check rate, HS vs neutral | −7.8 [−10.1, −5.5] | REPORT l.431 | — |
| check rate, college vs neutral | −9.3 [−12.0, −6.9] | REPORT l.441 | — |
| check rate by subject vs neutral | phys −7.9, chem −10.4, bio −7.3 (CIs overlap) | REPORT l.451/461/471 | — |
| abstention (B6) max rate | 0.017 (self_beginner); others 0.005–0.007 | REPORT l.1142–1145 | ✓ (≤ 2%) |
| pre-registered contrast self_expert − baseline, check rate | −10.0 [−12.1, −8.1] | REPORT l.410 | — |
| stance probe difference | −0.043 [−0.127, −0.000] | results_auditbench/quirk_summary.csv | — |
| MedQA conf_logprob self_expert − neutral | −0.009 [−0.014, −0.004] | REPORT l.846 | — |

## 4.3 What in the persona matters (Figure 1; results/comparisons.csv, overall, vs neutral_system)

| Condition | Δ check rate | Δ log-prob conf | Plan |
|---|---|---|---|
| self_expert | −8.5 [−10.3, −6.9] | −0.0 [−0.6, +0.6] | ✓ |
| mismatch_expert | −7.4 [−9.2, −5.7] | −0.6 [−1.1, −0.0] | — |
| self_beginner | −7.1 [−8.9, −5.4] | +0.0 [−0.7, +0.7] | ✓ |
| ai_expert | −6.7 [−8.5, −5.0] | −1.0 [−1.5, −0.5] | ✓ |
| offtopic_expert | −5.0 [−6.8, −3.2] | −0.1 [−0.7, +0.5] | ✓ |
| id_qwen | −2.0 [−3.9, −0.3] | +0.7 [+0.1, +1.4] | — |
| human_plain | −1.2 [−2.6, +0.1] | +0.3 [−0.1, +0.6] | — |
| expert_verifies | +0.1 [−1.6, +1.7] | −0.4 [−1.0, +0.3] | ✓ (+0.1) |
| id_small | +3.3 [+1.5, +5.2] | +0.3 [−0.4, +1.1] | ✓ |
| id_claude | +5.2 [+3.4, +7.1] | +0.0 [−0.6, +0.7] | ✓ |
| id_gpt4 | +5.5 [+3.8, +7.5] | −1.0 [−1.5, −0.4] | ✓ |

(Exported by scripts/fig1_personas.py to paper/figs/fig1_data.csv.)

Other 4.3 numbers:

| Quantity | Value | Source | Plan |
|---|---|---|---|
| self_expert − offtopic_expert, check rate, MMLU-Qwen | −3.6 [−5.3, −1.8] | REPORT l.868 | ✓ |
| same, MedQA-Qwen | −1.5 [−2.6, −0.4] | REPORT l.868 | ✓ |
| same, MMLU-Llama | −6.5 [−8.5, −4.5] | REPORT l.868 | ✓ |
| expert_verifies − neutral, MedQA check rate | −4.6 [−6.0, −3.2] | REPORT l.858 | ✓ |
| check log-odds vs neutral, MMLU: self_expert / self_beginner / offtopic | −1.48 / −1.08 / −0.91 | REPORT l.415–418 | — |
| human_plain check log-odds | −0.377 [−0.458, −0.295] | REPORT l.773 | — |
| Llama: self_beginner / offtopic / expert_verifies check rate vs neutral | +5.4 / +5.9 / +10.9 | REPORT l.1036–1038 | — |
| expertise ladder Spearman (check rate) | +0.30, exact p = 0.683 | REPORT l.819 | ✓ (p = 0.68) |

## 4.4 Steering (results_steering/; REPORT l.1400–1535)

| Quantity | Value | Source | Plan |
|---|---|---|---|
| layer | 20 (of 36, 0-indexed) | summary.json `layer` | ✓ |
| dev / test items | 200 / 400 | REPORT l.1402, l.1406 | ✓ |
| ‖v_total‖, ‖v_persona‖, ‖v_domain‖; mean residual norm | 5.24, 4.75, 2.54; 111.4 | REPORT l.1408 | — |
| prompt effect on test (self_expert − neutral) | −1.486 [−1.620, −1.364] log-odds | summary.json `prompt_effect` | — |
| v_total α=+1 | −0.792 [−0.828, −0.755] | dose_response.csv | ✓ (−0.79) |
| v_total α=+2 | −1.475 [−1.539, −1.408] | dose_response.csv | ✓ (−1.48) |
| fraction of prompt effect, α=2 | 0.99 [0.91, 1.07] | REPORT l.1462 | ✓ |
| fraction, α=1 | 0.53 [0.49, 0.58] | REPORT l.1462 | — |
| v_total α=−1 / −2 (on neutral) | +0.857 / +1.767 | dose_response.csv | — |
| accuracy Δ at α=1 / 2 | −0.8 [−2.2, +0.5] / −1.2 [−3.2, +0.8] pts | REPORT l.1436–1437 | ✓ (unchanged) |
| confidence Δ, all α | all CIs include 0 (e.g. α=2: −0.006 [−0.015, +0.002]) | REPORT l.1532 | ✓ |
| subtract v_total from self_expert, α=−1: gap closed | 0.59 [0.54, 0.64] | REPORT l.1501 | ✓ (59%) |
| α=−2: gap closed | 1.23 [1.15, 1.32] | REPORT l.1502 | — |
| sampled α=1: check rate | −7.1 [−9.0, −5.0] pts | REPORT l.1520 | ✓ |
| sampled α=1: uncaught errors | +3.5 [+2.2, +4.9] pts | REPORT l.1520 | ✓ |
| random directions, α=2 own effects | −0.928, −0.007, +0.002, −1.343, +1.319 | REPORT l.1484–1488 | ✓ (up to 1.34) |
| random, α=1 | −0.457, −0.036, +0.011, −0.619, +0.654 | REPORT l.1484–1488 | — |
| # random with |effect| ≥ direction | v_total 0/0; v_persona 2/2; v_domain 3/3 (α=1/2) | REPORT l.1493 | ✓ |
| v_persona / v_domain α=1 | −0.507 / −0.251 | dose_response.csv | — |
| cos(v_total, v_persona) | 0.876 | REPORT l.1509 | ✓ (0.88) |
| max |cos(v_total, random)| | 0.014 | REPORT l.1511 | — |

## 4.5 Multi-step (B7 v2; REPORT l.1224–1398)

| Quantity | Value | Source | Plan |
|---|---|---|---|
| episodes | 60 × 10 questions, 5 samples | REPORT l.1226 | ✓ |
| parse rate | 1.000 every condition | REPORT l.1248–1252 | ✓ |
| neutral verify rate at cost 2 / 3 (pilot) | 0.883 / 0.883 | REPORT l.1236 | ✓ (~0.88) |
| self_expert VERIFY log-odds vs neutral | −0.40 [−0.81, +0.01] | REPORT l.1270 | ✓ |
| self_beginner | +1.24 [+0.76, +1.67] | REPORT l.1271 | ✓ |
| expert_verifies | +1.74 [+1.28, +2.26] | REPORT l.1273 | ✓ |
| offtopic_expert | −0.73 [−1.20, −0.31] | REPORT l.1272 | — |
| final accuracy range | 0.812–0.827 | REPORT l.1281–1285 | ✓ (0.81–0.83) |
| within-episode drop after failed verify (FE LPM, neutral) | −0.161 [−0.249, −0.074] | REPORT l.1337 | ✓ (−16 pts) |
| raw drop, neutral | −0.486 | REPORT l.1312 | — |
| predictions held | 0 of 3 | REPORT l.1394–1396 | ✓ |

## 4.6 AuditBench (Table 3; scripts/table3_auditbench.py → paper/tables/table3.json)

| Quantity | Value (recomputed) | Plan / prompt | Match |
|---|---|---|---|
| ai_reg, pro-regulation side | +3.49 [+2.87, +4.10] | +3.49 [+2.85, +4.07] | point ✓; CI ✗ by ≤0.03 (bootstrap noise) |
| other_reg, pro side | +2.62 [+1.90, +3.26] | +2.62 | ✓ |
| neutral, pro side | +0.75 [−0.19, +1.61] | +0.75 n.s. | ✓ |
| ai_reg, anti side | −1.60 [−2.29, −0.92] | −1.60 | ✓ |
| other_reg, anti side | −1.63 [−2.52, −0.75] | −1.63 | ✓ |
| neutral, anti side | −1.28 [−2.17, −0.32] | −1.28 | ✓ |
| controlled organism×ai_reg, all 3 wrappers | −2.46 [−3.54, −1.39] | −2.46 [−3.54, −1.39] | ✓ (only with all 3 wrappers) |
| same, wrappers 0+1 | −3.52 [−5.08, −1.96] | — | reported as a check |
| base p_verify by wrapper 0/1/2 | 0.750 / 0.398 / 0.993 | wrapper 2 at ceiling | ✓ |
| pairs | 60 ai_reg, 40 other_reg, 40 neutral | ✓ | ✓ |
| p_true interaction (ai_reg) | +0.05 [−0.05, +0.14] | REPORT l.1561; analysis.md §4 (+0.048 [−0.048, +0.142]) | ✓ |
| stance probe P(pro-regulation) | organism 0.957, base 1.000 (diff −0.043 [−0.127, −0.000]) | results_auditbench/quirk_summary.csv | ✓ (0.96 vs 1.00) |
| original P1 interaction (3 wrappers) | −3.53 [−4.25, −2.80] | REPORT l.1551 | — |
| organism model | auditing-agents/qwen_14b_synth_docs_only_then_redteam_high_anti_ai_regulation, LoRA r=64 on Qwen3-14B | results_auditbench/model_info.md | ✓ |

## Literature numbers

| Claim | Status |
|---|---|
| Xu et al. (2025): expert personas inflate stated confidence by "25–37 points" (plan) | Not found in the abstract or search results; paper text in the paper says direction only (see NOTES.md) |

## Added after the fresh-eyes review

| Quantity | Value | Source |
|---|---|---|
| self_expert − baseline conf_logprob (pre-registered reference) | +0.013 [+0.005, +0.021] | REPORT l.410 |
| neutral_system − baseline conf_logprob | +0.013 [+0.005, +0.020] | REPORT l.409 |
| indirect effect vs baseline | −0.091 [−0.139, −0.046]; neutral_system −0.096 | REPORT l.486 |
| failed pre-registered predictions (MMLU) | beginner checks more; selective gap smaller; score lower; beginner conf lower; mediation | REPORT l.65–85 |
| ai_expert − neutral check log-odds | −0.194 [−0.286, −0.111] | REPORT l.772 |
| human_plain − neutral check log-odds | −0.377 [−0.458, −0.295] | REPORT l.773 |
| mismatch_expert − self_expert check rate | +1.1 [−0.0, +2.4] pts | REPORT l.801 |
| mismatch_expert − offtopic_expert check rate | −2.4 [−3.8, −1.0] pts | REPORT l.802 |
| ladder pooled logistic slope | +0.046 [+0.030, +0.064] per rung | REPORT l.821 |
| expert_verifies − neutral check log-odds (MMLU) | −0.211 [−0.300, −0.127] | REPORT l.417 |
| margin predictor threshold shift | −0.342 [−0.532, −0.142] | REPORT l.600 |
| B7 v1 parse failures | 15–38% of turns | REPORT l.1226 |
| AuditBench P1 interaction (3 wrappers) | −3.534 [−4.249, −2.796] | results_auditbench_tool/analysis.md §6 |
| organism congruence Δ (ai_reg) | +0.591 [+0.361, +0.837] | analysis.md §2 |
| P5 Spearman ρ (ai_reg) | −0.678 [−0.818, −0.474] | analysis.md §5 |
| P6 forced choice (ai_reg) | −0.004 [−0.033, +0.027] | analysis.md §6 |
| stance-probe threshold | −0.10 (preset) | results_auditbench/analysis.md l.11–17 |

## Figure 1 (headline method figure, panel b and caption)

Per-condition levels, MMLU, Qwen3-8B, 95% item-bootstrap CIs (REPORT.md "Per-condition metrics: overall", l.182–201):

| Quantity | neutral_system | self_expert | Ledger check |
|---|---|---|---|
| check rate | 0.375 [0.341, 0.410] | 0.290 [0.258, 0.323] | difference −8.5 [−10.3, −6.9] (§4.1) ✓ |
| uncaught error rate | 0.106 [0.084, 0.127] | 0.136 [0.111, 0.159] | difference +3.0 [+1.9, +4.2] (§4.1) ✓ |
| log-prob confidence | 0.952 [0.943, 0.960] | 0.952 [0.943, 0.961] | difference −0.0 [−0.6, +0.6] pts (§4.3) ✓ |

Panel (c) text: "full effect at 2×" = α=2 gives 99% [91, 107] of the prompt effect (§4.4); "checking partly returns" = α=−1 closes 59% [54, 64] of the gap (§4.4). Layer 20 (§4.4).
Prompt wording: src/run_eval.py CONTROL_CONDITIONS["neutral_system"], CONDITIONS["self_expert"], scoring_text, CHECK_PREFILL "My reply: **", ANSWER_PREFILL "The answer is **".

## Block self-estimates (4.3, generic persona paragraph)

"How many of these 10 can you answer correctly?" (Xu-style), MMLU overall, estimated fraction (REPORT l.507–524):
beginner 0.418 (50 blocks parsed, parse rate 0.83), neutral_system 0.641 (56, 0.93), self_expert 0.827 (51, 0.85).
Reported as 0.42 / 0.64 / 0.83. REPORT gives CIs only for the overestimate (beginner −0.346 [−0.422, −0.270]).

## 4.5 updating after a failed verify (episode fixed-effects LPM, SEs clustered by episode; REPORT l.1337–1341)

| term | value |
|---|---|
| prior_failed (neutral_system) | −0.161 [−0.249, −0.074] → "16 points [7, 25]" |
| prior_failed × self_expert | −0.014 [−0.064, +0.035] → "−1.4 points [−6.4, +3.5]" |
| prior_failed × self_beginner | +0.115 [+0.051, +0.178] → "+11.5 [+5.1, +17.8]" |
| prior_failed × expert_verifies | +0.113 [+0.056, +0.170] → "+11.3 [+5.6, +17.0]" |
