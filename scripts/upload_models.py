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

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
CARDS = Path(__file__).resolve().parent / "model_cards"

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


def incomplete(root: Path) -> list[str]:
    """Model directories under root that check_weights rejects.

    Never publish a half-copied checkpoint: that is exactly how
    nx-nusabert-mad-export ended up as a 0-byte file nobody noticed.
    """
    import json

    from check_weights import check

    bad = []
    for cfg_path in sorted(root.rglob("config.json")):
        d = cfg_path.parent
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            bad.append(d.relative_to(root).as_posix())
            continue
        if check(d, cfg)[1]:
            bad.append(d.relative_to(root).as_posix())
    return bad


def folder_size(path: Path, ignore: list[str]) -> int:
    skip = {i.rstrip("/*") for i in ignore}
    return sum(
        f.stat().st_size
        for f in path.rglob("*")
        if f.is_file() and not any(
            f.relative_to(path).as_posix().startswith(s + "/") for s in skip
        )
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="rakdaf08", help="Hugging Face username or org")
    # Default to private: the hub's own default is public, and a repo published
    # early cannot be un-published from anyone who already fetched it.
    ap.add_argument("--public", action="store_true",
                    help="create the repos public (default: private)")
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
        ignore = incomplete(src)
        size = folder_size(src, ignore)
        total += size
        print(f"{args.user}/{name:18s} <- {rel:14s} {human(size):>8s}"
              + (f"   skipping incomplete: {', '.join(ignore)}" if ignore else ""))
    print(f"{'total':18s}    {'':14s} {human(total):>8s}")
    print(f"visibility: {'public' if args.public else 'private'}")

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
        ignore = [f"{i}/*" for i in incomplete(src)]

        print(f"\n--- {repo_id} ---")
        api.create_repo(repo_id, repo_type="model", private=not args.public, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(CARDS / card),
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message="add model card",
        )
        # One commit per model directory rather than one for the whole tree.
        # upload_folder commits atomically at the end, so a 2.7 GB tree that
        # stalls near the finish leaves the repo empty and the whole transfer
        # has to start over. Per-directory commits land as they go, and the
        # already-on-hub check below makes a retry skip what arrived.
        done = set(api.list_repo_files(repo_id, repo_type="model"))
        skip = {i.rstrip("/*") for i in ignore}
        units = sorted(d for d in src.iterdir() if d.is_dir() and d.name not in skip)
        loose = sorted(f for f in src.iterdir() if f.is_file())

        for i, d in enumerate(units, 1):
            want = {f"{d.name}/{f.relative_to(d).as_posix()}"
                    for f in d.rglob("*") if f.is_file()}
            if want <= done:
                print(f"  [{i}/{len(units)}] {d.name}: already on the hub, skipped")
                continue
            print(f"  [{i}/{len(units)}] {d.name}: {human(folder_size(d, []))}", flush=True)
            api.upload_folder(
                folder_path=str(d),
                path_in_repo=d.name,
                repo_id=repo_id,
                commit_message=f"add {name} {d.name}",
            )

        for f in loose:
            if f.name in done:
                continue
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name,
                            repo_id=repo_id, commit_message=f"add {f.name}")

        print(f"done: https://huggingface.co/{repo_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
