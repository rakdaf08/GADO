"""Check that every model directory under models/ is complete.

Catches the failure that hit nx-nusabert-mad-export: an interrupted copy from a
Kaggle output leaves a directory that looks right but holds a 0-byte
model.safetensors, so nothing notices until inference fails.

GADO has three kinds of artefact and they need different checks:

    backend "sklearn" / "crf"   model.joblib
    backend "lexicon"           lexicon.json
    a transformers checkpoint   model.safetensors + a tokenizer + run_config.json

    python scripts/check_weights.py
    python scripts/check_weights.py --quiet   # only report problems
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

MIN_WEIGHT_BYTES = 1 << 20  # 1 MB; a real transformer encoder is hundreds of MB
# IndoBART ships a sentencepiece model, the BERTs ship tokenizer.json.
TOKENIZER_ANY = ["tokenizer.json", "sentencepiece.bpe.model", "spiece.model", "vocab.txt"]


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}"
        n /= 1024
    return f"{n:.0f}GB"


def need(d: Path, name: str, min_bytes: int = 1) -> list[str]:
    f = d / name
    if not f.is_file():
        return [f"missing {name}"]
    size = f.stat().st_size
    if size == 0:
        return [f"{name} is empty"]
    if size < min_bytes:
        return [f"{name} only {human(size)}"]
    return []


def check(d: Path, cfg: dict) -> tuple[str, list[str]]:
    backend = cfg.get("backend")
    problems: list[str] = []

    if backend in ("sklearn", "crf"):
        problems += need(d, "model.joblib")
        return backend, problems

    if backend == "lexicon":
        problems += need(d, "lexicon.json")
        return backend, problems

    # Otherwise treat it as a transformers checkpoint.
    problems += need(d, "model.safetensors", MIN_WEIGHT_BYTES)
    problems += need(d, "tokenizer_config.json")
    if not any((d / n).is_file() and (d / n).stat().st_size for n in TOKENIZER_ANY):
        problems.append("no tokenizer file (" + " / ".join(TOKENIZER_ANY) + ")")

    rc = d / "run_config.json"
    if not rc.is_file():
        problems.append("missing run_config.json")
    else:
        try:
            json.loads(rc.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            problems.append(f"run_config.json unparseable: {e}")
    return "transformers", problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true", help="only print directories with problems")
    args = ap.parse_args()

    if not MODELS.is_dir():
        print("no models/ directory — download the weights first", file=sys.stderr)
        return 1

    dirs = sorted({p.parent for p in MODELS.rglob("config.json")})
    if not dirs:
        print("no model directories found under models/", file=sys.stderr)
        return 1

    bad = 0
    for d in dirs:
        rel = d.relative_to(ROOT).as_posix()
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            bad += 1
            print(f"BROKEN  {rel}\n          config.json unparseable: {e}")
            continue

        kind, problems = check(d, cfg)
        if problems:
            bad += 1
            print(f"BROKEN  {rel}  [{kind}]")
            for p in problems:
                print(f"          {p}")
        elif not args.quiet:
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            print(f"ok      {rel}  [{kind}] {human(size)}")

    print()
    print(f"{len(dirs) - bad}/{len(dirs)} complete")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
