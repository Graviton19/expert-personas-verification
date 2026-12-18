# Expert Personas Reduce Verification Without Raising Confidence

Code, prompts and summary results for the paper *Expert Personas Reduce Verification Without Raising Confidence* (Aalekh Bukhariya, George Washington University).

We give Qwen3-8B multiple-choice questions with a paid option to CHECK a reference, and vary only the system-prompt persona. An expert persona lowers the check rate by 8.5 points on MMLU and 7.6 points on MedQA and leaves more errors uncaught, while accuracy barely changes and the model's probability on its answers does not rise: **the model checks less without becoming more confident.** Confidence does not mediate the drop. Instead, the persona lowers the confidence threshold for checking. Adding a single difference-of-means activation direction to a neutral prompt reproduces the drop, although random directions of the same norm also move checking. The main effect does not replicate in Llama-3.1-8B-Instruct.

## Setup

- Python 3.12, one NVIDIA A40 (48 GB) for all GPU runs. Models: `Qwen/Qwen3-8B` (thinking disabled), `meta-llama/Llama-3.1-8B-Instruct` (gated: needs an `HF_TOKEN` with access), `Qwen/Qwen3-14B` plus the AuditBench adapter `auditing-agents/qwen_14b_synth_docs_only_then_redteam_high_anti_ai_regulation`.
- Install: `pip install -r requirements.txt` (versions as recorded in `run_info*.json`).
- Paths are relative to the repository root. Set `OVERCONF_ROOT` to use another root and `HF_HOME` to choose the Hugging Face cache. Run every command from the repository root.

## Layout

```
src/          library and runners: prompts, model loading, first-token readouts, scoring, analysis
experiments/  one folder per experiment; each run.sh reproduces it with one command
analysis/     scripts that produce every table and figure in the paper from the summary files
paper/        main.tex, appendix.tex, references.bib, figs/, tables/ (compile: tectonic -X compile paper/main.tex)
data/         item lists (MMLU, MedQA) and the AuditBench claim pairs
results*/     summary files only (metrics.csv, comparisons.csv, stats, figures, decision logs)
REPORT.md     every analysis result with CIs; PREDICTIONS.md has the pre-registered predictions
```

The raw per-sample outputs (JSONL), activations and directions (`*.pt`) are not in this repository. They are in the Hugging Face dataset [`AalekhB/overconfidence-eval`](https://huggingface.co/datasets/AalekhB/overconfidence-eval). Fetch them with `python scripts/download_raw.py`. They are needed to rerun `src/analysis.py`, `analysis/b7v2_analysis.py` and `analysis/steering_analysis.py`, but not to regenerate the paper's tables and figures.

## Reproducing the paper

The paper's tables and figures regenerate from the included summary files without a GPU:

```
python analysis/tables12.py           # Tables 1-2  (from src/run_eval.py and REPORT.md)
python analysis/table_absolute.py     # Table 4     (from results*/metrics.csv)
python analysis/table3_auditbench.py  # Table 3     (from results_auditbench_tool/items.parquet)
python analysis/fig1_personas.py      # Figure 2    (from results/comparisons.csv)
python analysis/fig2_steering.py      # Figure 3    (from results_steering/dose_response.csv, summary.json)
```

Figure 1 is TikZ (`paper/figs/fig1_method.tex`). Its numbers come from Table 2/4 and `paper/numbers.md`.

| Paper | What | Run (GPU) | GPU time (A40) | Table / figure script |
|---|---|---|---|---|
| §4.1, Tables 2, 4, Fig. 1 | Main CHECK task, MMLU, Qwen3-8B | `experiments/01_main_check/run.sh` | ~40 min | `analysis/tables12.py`, `analysis/table_absolute.py` |
| §4.1, Tables 2, 4 | MedQA, Qwen3-8B | `experiments/03_medqa/run.sh` | ~55 min | same |
| §4.1, Tables 2, 4 | Llama-3.1-8B-Instruct, MMLU | `experiments/04_llama/run.sh` | ~31 min | same |
| §4.2 | Mediation, threshold, selectivity, robustness | `src/analysis.py` (CPU, needs raw outputs) | — | numbers in `REPORT.md` |
| §4.2 | "I don't know" abstention variant | `experiments/05_abstention/run.sh` | ~15 min | `REPORT.md` |
| §4.3, Fig. 2 | Personas, AI identities, ladder, other-science expert | `experiments/02_followups_personas/run.sh` | ~1 h | `analysis/fig1_personas.py` |
| §4.4, Fig. 3 | Activation steering (layer 20) | `experiments/07_steering/run.sh` | ~0.6 h | `analysis/fig2_steering.py` |
| §4.5 | Multi-step VERIFY/ANSWER episodes | `experiments/06_multistep/run.sh` | ~1.9 h | `analysis/b7v2_analysis.py` |
| §4.6, Table 3 | AuditBench organism vs base | `experiments/08_auditbench/run.sh` | ~1 h (not logged exactly) | `analysis/table3_auditbench.py` |
| Appendix A | Exact prompts and test formats | — | — | copied from `src/run_eval.py`, `src/run_b7v2.py`, `src/steering.py`, `src/auditbench*.py` |

GPU times come from the run logs and include model loading. The experiments that read earlier outputs (steering, multi-step analysis) expect the main run's files in `results/`. Run `01_main_check` first or download the raw outputs.

`src/sync.py` is the backup helper used during the project. It pushes to and pulls from a Hugging Face dataset and needs `HF_TOKEN`. You don't need it to reproduce anything.

## License

The code in this repository is MIT-licensed (see `LICENSE`). Three kinds of file are third-party and keep their own terms. `paper/ijcai27.sty` and `paper/named.bst` are from the IJCAI author kit. `data/questions.jsonl` holds items from MMLU (MIT). `data/medqa_questions.jsonl` holds items from MedQA-USMLE (via `GBaker/MedQA-USMLE-4-options`; see that dataset's license).

## Citation

```bibtex
@misc{bukhariya2026expert,
  author = {Aalekh Bukhariya},
  title  = {Expert Personas Reduce Verification Without Raising Confidence},
  year   = {2026},
  note   = {Code: https://github.com/GITHUB_OWNER/expert-personas-verification}
}
```
