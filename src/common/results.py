"""Shared experiment log (project-spec.md section 9).

Every experiment writes rows to results/{task}_results.csv with columns
exp_id, model, lang, config, metric_name, value, timestamp, seed.
Re-running an experiment replaces its old rows instead of appending duplicates.
"""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
COLUMNS = ["exp_id", "model", "lang", "config", "metric_name", "value", "timestamp", "seed"]
KEY = ["exp_id", "model", "lang", "config", "metric_name"]
SEED = 42


def log_results(task: str, exp_id: str, model: str, lang: str, config: str, metrics: dict, seed: int = SEED) -> None:
    path = RESULTS / f"{task}_results.csv"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new = pd.DataFrame([{"exp_id": exp_id, "model": model, "lang": lang, "config": config,
                         "metric_name": k, "value": round(float(v), 4), "timestamp": now, "seed": seed}
                        for k, v in metrics.items()], columns=COLUMNS)
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(KEY).index.isin(new.set_index(KEY).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    new.to_csv(path, index=False)


def merge(task: str, other: Path) -> int:
    """Upsert rows from another copy of a results file (e.g. one downloaded from Kaggle)."""
    path = RESULTS / f"{task}_results.csv"
    incoming = pd.read_csv(other)
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(KEY).index.isin(incoming.set_index(KEY).index)
        incoming = pd.concat([old[keep], incoming], ignore_index=True)
    incoming[COLUMNS].to_csv(path, index=False)
    return len(incoming)


def table(task: str, exp_id: str | None = None, metric: str | None = None) -> pd.DataFrame:
    """Pivot of results/{task}_results.csv ready to paste into a slide."""
    df = pd.read_csv(RESULTS / f"{task}_results.csv")
    if exp_id:
        df = df[df.exp_id == exp_id]
    if metric:
        df = df[df.metric_name == metric]
    return df.pivot_table(index=["exp_id", "config", "model"], columns=["lang", "metric_name"], values="value")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="show or merge results/{task}_results.csv")
    ap.add_argument("task", choices=["task1", "task2", "task3", "e2e"])
    ap.add_argument("--merge", type=Path, help="results csv to upsert, e.g. downloaded from Kaggle")
    ap.add_argument("--exp")
    ap.add_argument("--metric")
    args = ap.parse_args()
    if args.merge:
        print(f"{merge(args.task, args.merge)} rows in results/{args.task}_results.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(table(args.task, args.exp, args.metric).round(3))
