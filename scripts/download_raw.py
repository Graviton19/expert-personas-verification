"""Download the full raw outputs (per-sample JSONL, activations, logs) from the Hugging Face dataset.

The GitHub repository keeps only small summary files. Run this to get everything needed by src/analysis.py,
analysis/b7v2_analysis.py and analysis/steering_analysis.py:

    python scripts/download_raw.py                 # all files, into the repository root
    python scripts/download_raw.py --pattern "results_medqa/*"

Uses HF_TOKEN from the environment if the dataset is private.
"""
import argparse
import os

from huggingface_hub import snapshot_download

REPO = os.environ.get("OVERCONF_HF_REPO", "AalekhB/overconfidence-eval")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", action="append", default=None, help="glob(s) to download; default: everything")
    args = ap.parse_args()
    snapshot_download(REPO, repo_type="dataset", local_dir=ROOT, allow_patterns=args.pattern,
                      token=os.environ.get("HF_TOKEN"))
    print(f"downloaded {REPO} -> {ROOT}")


if __name__ == "__main__":
    main()
