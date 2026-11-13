"""Audit a downloaded NusaWrites MT run without rerunning GPU training or inference.

Checks checkpoint selection, prediction/reference alignment, and recomputed
test scores against the result log. Run after importing the Kaggle artifacts.
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from src.common.training import write_json
from src.data.config import ROOT
from src.task2_mt.evaluate import score
from src.task2_mt.prepare_data import load_splits


def verify(run_dir: Path, pred_dir: Path, results_file: Path) -> dict:
    settings = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    history = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))
    if settings.get("smoke_test"):
        raise ValueError("Expected a production training run, not smoke-test weights")
    valid = [row for row in history if "eval_chrf" in row]
    if not valid:
        raise ValueError("No validation history")
    if any(not math.isfinite(row["eval_chrf"]) for row in valid):
        raise ValueError("Nonfinite validation metric")
    best = max(valid, key=lambda row: row["eval_chrf"])
    if not math.isclose(best["eval_chrf"], selection["best_metric"], abs_tol=1e-9):
        raise ValueError("Selected checkpoint is not the best validation chrF++")
    checkpoint_step = int(Path(selection["best_checkpoint"]).name.rsplit("-", 1)[1])
    if checkpoint_step != best["step"]:
        raise ValueError("Selected checkpoint step does not match validation history")
    frames, _ = load_splits(settings["langs"], train_fraction=settings["train_fraction"])
    log = pd.read_csv(results_file)
    audit = {"verified": True, "best_epoch": best["epoch"], "best_step": best["step"],
             "stopped_epoch": max(row["epoch"] for row in valid), "best_validation_chrf++": best["eval_chrf"],
             "holdout_and_split_checks": "passed", "languages": {}}
    for lang in settings["langs"]:
        meta = json.loads((pred_dir / f"{lang}-evaluation.json").read_text(encoding="utf-8"))
        if meta["dataset"] != "nusawrites" or meta["split"] != "test":
            raise ValueError("This audit expects NusaWrites test predictions")
        detail = pd.read_csv(pred_dir / f"{lang}-details.csv", dtype=str, keep_default_na=False)
        expected = frames["test"][frames["test"].lang.eq(lang)].reset_index(drop=True)
        if len(detail) != meta["count"] or len(detail) != len(expected):
            raise ValueError(f"{lang}: prediction count mismatch")
        for actual, reference in (("id", "id"), ("tgt_text", "source"), ("ind_text", "target")):
            if detail[actual].tolist() != expected[reference].tolist():
                raise ValueError(f"{lang}: {actual} is not aligned with the local test set")
        if detail.prediction.str.strip().eq("").any():
            raise ValueError(f"{lang}: empty translations")
        hypothesis_files = list(pred_dir.glob(f"*-{lang}.txt"))
        if len(hypothesis_files) != 1:
            raise ValueError(f"{lang}: expected exactly one prediction text file")
        hypothesis_file = hypothesis_files[0]
        if hypothesis_file.read_text(encoding="utf-8").splitlines() != detail.prediction.tolist():
            raise ValueError(f"{lang}: prediction text file differs from detail CSV")
        model_name = hypothesis_file.name[:-len(f"-{lang}.txt")]
        metrics, sigs = score(detail.prediction.tolist(), detail.ind_text.tolist())
        if sigs != meta["signatures"]:
            raise ValueError(f"{lang}: SacreBLEU signature mismatch")
        for name, value in metrics.items():
            if not math.isclose(value, meta["metrics"][name], abs_tol=1e-9):
                raise ValueError(f"{lang}: recomputed {name} differs from evaluation metadata")
            rows = log[(log.lang == lang) & (log.model == model_name) &
                       (log.metric_name == name) & (log.config == f"{meta['dataset']}-{meta['split']}-beam{meta['beam']}")]
            if len(rows) != 1 or not math.isclose(value, rows.iloc[0].value, abs_tol=5.1e-5):
                raise ValueError(f"{lang}: {name} result log mismatch or ambiguous experiment")
        audit["languages"][lang] = {"count": len(detail), "metrics": metrics,
             "source_unchanged_count": int(detail.prediction.eq(detail.tgt_text).sum()), "signatures": sigs}
    return audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=ROOT / "models/task2/indobart-multi")
    ap.add_argument("--pred-dir", type=Path, default=ROOT / "results/task2_preds/B1-indobart-multi-indobart-multi-nusawrites-test-beam5")
    ap.add_argument("--results-file", type=Path, default=ROOT / "results/task2_results.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/task2_run_verification.json")
    args = ap.parse_args()
    audit = verify(args.run_dir, args.pred_dir, args.results_file)
    write_json(args.out, audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
