"""Publish GADO's trained weights to the Hugging Face Hub.

Three repos, one per pipeline stage, each mirroring the layout the code
already expects under models/:

    rakdaf08/gado-lid          <- models/task1
    rakdaf08/gado-mt-indobart  <- models/task2
    rakdaf08/gado-sentiment    <- models/task3

So a user restores a working checkout with:

    hf download rakdaf08/gado-lid         --local-dir models/task1
    hf download rakdaf08/gado-mt-indobart --local-dir models/task2
    hf download rakdaf08/gado-sentiment   --local-dir models/task3

Log in first with `hf auth login`, then:

    python scripts/upload_models.py --dry-run   # list what would go up
    python scripts/upload_models.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARDS = Path(__file__).resolve().parent / "model_cards"

# Incomplete export: 4 KB, no run_config.json, unreachable from predict.py.
SKIP = {"task3/nx-nusabert-mad-export"}

REPOS = [
    ("gado-lid", "models/task1", "gado-lid.md"),
    ("gado-mt-indobart", "models/task2", "gado-mt-indobart.md"),
    ("gado-sentiment", "models/task3", "gado-sentiment.md"),
]


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def folder_size(path: Path, ignore: list[str]) -> int:
    skip_parts = {Path(p).name for p in ignore}
    return sum(
        f.stat().st_size
        for f in path.rglob("*")
        if f.is_file() and not set(f.relative_to(path).parts) & skip_parts
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="rakdaf08", help="Hugging Face username or org")
    ap.add_argument("--private", action="store_true", help="create the repos private")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, upload nothing")
    ap.add_argument("--only", action="append", default=[],
                    help="repo suffix to limit to, e.g. --only gado-sentiment")
    args = ap.parse_args()

    plan = [r for r in REPOS if not args.only or r[0] in args.only]
    if not plan:
        print(f"nothing matches --only {args.only}", file=sys.stderr)
        return 1

    total = 0
    for name, rel, card in plan:
        src = ROOT / rel
        if not src.is_dir():
            print(f"missing {rel} — train or download the weights first", file=sys.stderr)
            return 1
        if not (CARDS / card).is_file():
            print(f"missing model card {card}", file=sys.stderr)
            return 1
        ignore = [p.split("/", 1)[1] for p in SKIP if p.startswith(Path(rel).name + "/")]
        size = folder_size(src, ignore)
        total += size
        print(f"{args.user}/{name:18s} <- {rel:14s} {human(size):>8s}"
              + (f"   skipping {', '.join(ignore)}" if ignore else ""))
    print(f"{'total':18s}    {'':14s} {human(total):>8s}")

    if args.dry_run:
        print("\ndry run, nothing uploaded")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()["name"]
    print(f"\nlogged in as {who}")

    for name, rel, card in plan:
        repo_id = f"{args.user}/{name}"
        src = ROOT / rel
        ignore = [f"{p.split('/', 1)[1]}/*" for p in SKIP
                  if p.startswith(Path(rel).name + "/")]

        print(f"\n--- {repo_id} ---")
        api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(CARDS / card),
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message="add model card",
        )
        api.upload_folder(
            folder_path=str(src),
            repo_id=repo_id,
            ignore_patterns=ignore or None,
            commit_message=f"add GADO {name} weights",
        )
        print(f"done: https://huggingface.co/{repo_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
