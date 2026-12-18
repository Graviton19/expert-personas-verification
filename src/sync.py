"""Hugging Face sync: the private dataset repo is the source of truth (except model weights)."""
import os
import sys
from huggingface_hub import HfApi, snapshot_download, whoami

ROOT = os.environ.get("OVERCONF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PUSH_PATTERNS = ["pilot_chess/**", "data/**", "src/**", "results/**", "figures/**",
                 "results_*/**", "run_info_*.json", "llama_template_check.log", "*_run.log", "*_pilot*.log",
                 "scripts/**", "OVERNIGHT_LOG.md", "overnight_logs/**",
                 "PREDICTIONS.md", "REPORT.md", "SUMMARY.md", "run_info.json"]
IGNORE = ["cache/**", "**/*.zst", "**/__pycache__/**", "**/*.pyc", "**/*.lock"]


def _token():
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN not set")
    return tok


def repo_id():
    return f"{whoami(token=_token())['name']}/overconfidence-eval"


def ensure_repo():
    api = HfApi(token=_token())
    rid = repo_id()
    api.create_repo(rid, repo_type="dataset", private=True, exist_ok=True)
    return api, rid


def pull():
    api, rid = ensure_repo()
    files = api.list_repo_files(rid, repo_type="dataset")
    if [f for f in files if f != ".gitattributes"]:
        snapshot_download(rid, repo_type="dataset", local_dir=ROOT, token=_token())
        print(f"[sync] pulled {len(files)} files from {rid}")
    else:
        print(f"[sync] {rid} is empty; nothing to pull")


def push(message):
    """Upload tracked folders. Raises on failure (never fails silently)."""
    try:
        api, rid = ensure_repo()
        api.upload_folder(folder_path=ROOT, repo_id=rid, repo_type="dataset",
                          allow_patterns=PUSH_PATTERNS, ignore_patterns=IGNORE,
                          commit_message=message)
        print(f"[sync] pushed: {message}")
    except Exception as e:
        print(f"[sync] PUSH FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pull"
    if cmd == "pull":
        pull()
    else:
        push(" ".join(sys.argv[2:]) or "manual push")


def delete(paths, message):
    """Delete files from the HF repo (used once to move the chess pilot under pilot_chess/)."""
    api, rid = ensure_repo()
    existing = set(api.list_repo_files(rid, repo_type="dataset"))
    paths = [p for p in paths if p in existing]
    if paths:
        api.delete_files(rid, paths, repo_type="dataset", commit_message=message)
    print(f"[sync] deleted {len(paths)} files: {message}")
