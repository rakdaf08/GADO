"""Read and audit the shared MT splits. Never rebuild another member's splits.

Run: python -m src.task2_mt.prepare_data --check-only
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.data.config import CORE_LANGS, PROCESSED, SEED, SPLITS


def read_pairs(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run src.data.download, clean, and build_splits first.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"id", "tgt_text", "ind_text"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(df.columns))}")
    if df.empty or df[list(required)].apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError(f"{path}: empty dataset, id, source, or target")
    if df.id.duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    return df[["id", "tgt_text", "ind_text"]].copy()


def load_splits(langs=CORE_LANGS, data_dir: Path = PROCESSED / "mt",
                holdout_path: Path = PROCESSED / "holdout_ids.txt",
                train_fraction: float = 1.0, seed: int = SEED):
    """Return split frames with id/lang/source/target; audit BEFORE subsampling.

    Fractions use a fixed shuffled order per language, so 25% is a subset of
    50%. The entire validation and test sets are left unchanged.
    """
    if not 0 < train_fraction <= 1:
        raise ValueError("train_fraction must be in (0, 1]")
    if not langs or len(set(langs)) != len(langs) or set(langs) - set(CORE_LANGS):
        raise ValueError(f"Choose unique languages from {CORE_LANGS}")
    if not holdout_path.is_file():
        raise FileNotFoundError(f"Missing mandatory holdout: {holdout_path}")
    holdout = set(holdout_path.read_text(encoding="utf-8").splitlines())
    if not holdout or "" in holdout:
        raise ValueError("Holdout must contain nonempty ids")
    frames = {split: [] for split in SPLITS}
    report = {"seed": seed, "train_fraction": train_fraction,
              "holdout_count": len(holdout), "files": []}
    for lang in langs:
        for split in SPLITS:
            path = data_dir / f"{lang}-{split}.csv"
            df = read_pairs(path)
            if split == "train" and set(df.id) & holdout:
                raise ValueError(f"{lang}: train contains sentiment holdout ids")
            original_count = len(df)
            if split == "train":
                df = df.sample(frac=1, random_state=seed).head(max(1, int(len(df) * train_fraction)))
            df = df.rename(columns={"tgt_text": "source", "ind_text": "target"}).assign(lang=lang)
            frames[split].append(df[["id", "lang", "source", "target"]])
            report["files"].append({"lang": lang, "split": split, "path": str(path),
                                    "rows_available": original_count, "rows_used": len(df),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "text_sha256": hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()})
    # Check full files as well: a sampled-out contaminated row must still fail.
    ids = {s: set().union(*(set(read_pairs(data_dir / f"{l}-{s}.csv").id) for l in langs)) for s in SPLITS}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if ids[a] & ids[b]:
            raise ValueError(f"MT ids overlap between {a} and {b}, including across languages")
    report["holdout_sha256"] = hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    report["holdout_text_sha256"] = hashlib.sha256(holdout_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    return {s: pd.concat(v, ignore_index=True) for s, v in frames.items()}, report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--langs", nargs="+", choices=CORE_LANGS, default=CORE_LANGS)
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--check-only", action="store_true", help="audit without writing a report")
    ap.add_argument("--out", type=Path, default=PROCESSED / "mt" / "task2_data_report.json")
    args = ap.parse_args()
    frames, report = load_splits(args.langs, train_fraction=args.train_fraction)
    for split, df in frames.items():
        print(f"{split}: {df.groupby('lang').size().to_dict()} (total {len(df)})")
    print(f"PASS: holdout ({report['holdout_count']} ids), schema, empty values, duplicate ids, split isolation")
    if not args.check_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
