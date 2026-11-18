"""Train the sentence-level LID models (project-spec.md section 4.4, experiment A1).

Usage:
    python -m src.task1_lid.train --model fasttext      # or svm, nb, all
    python -m src.task1_lid.train --select              # pick best by valid macro-F1
    python -m src.task1_lid.train --model fasttext --smoke

Each model is fitted on data/processed/lid/train.csv, its softmax temperature on
valid.csv, and scored on test.csv. Saved to models/task1/sentence/<name>/ with
config.json, valid_probs.csv and test_probs.csv (evaluate.py reuses those).
NusaBERT is trained by nusabert.py (GPU) into the same folder layout.

--select compares valid macro-F1 only, never test, and writes
models/task1/sentence/best.json, which predict.py loads.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.common.results import SEED, log_results
from src.data.config import PROCESSED
from src.task1_lid.baselines import char_tfidf
from src.task1_lid.sentence import LABELS, MODELS_DIR, FastTextLID, SklearnLID

TASK = "task1"
FASTTEXT = {"dim": 100, "epoch": 25, "wordNgrams": 2, "minn": 2, "maxn": 5, "lr": 0.5,
            "bucket": 200_000,  # default 2M gives an 800 MB model.bin
            "thread": 8, "seed": SEED}  # 1 thread: valid macro-F1 0.870, 8 threads: ~0.95 (+-0.005)
MODEL_NAMES = {"svm": "char-tfidf-linearsvc", "nb": "char-tfidf-nb", "fasttext": "fasttext"}


def build(kind: str, ngram=(2, 5), class_weight=None):
    if kind == "svm":
        return SklearnLID(MODEL_NAMES[kind], make_pipeline(char_tfidf(ngram), LinearSVC(C=1.0, class_weight=class_weight, random_state=SEED)),
                          params={"ngram_range": list(ngram), "min_df": 2, "C": 1.0, "class_weight": class_weight})
    if kind == "nb":
        return SklearnLID(MODEL_NAMES[kind], make_pipeline(char_tfidf(ngram), MultinomialNB(alpha=0.01)),
                          params={"ngram_range": list(ngram), "min_df": 2, "alpha": 0.01})
    if kind == "fasttext":
        return FastTextLID(params=dict(FASTTEXT))
    raise ValueError(kind)


def load_splits(smoke: bool = False) -> dict[str, pd.DataFrame]:
    data = {s: pd.read_csv(PROCESSED / "lid" / f"{s}.csv") for s in ("train", "valid", "test")}
    if smoke:
        data = {s: df.groupby("label", group_keys=False).head(40) for s, df in data.items()}
    return data


def scores(y_true, y_pred) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro")}


def log_a1(name: str, y_true, y_pred, config: str = "sentence-12class") -> dict:
    res = scores(y_true, y_pred)
    log_results(TASK, "A1", name, "all", config, res)
    for lang, f in zip(LABELS, f1_score(y_true, y_pred, labels=LABELS, average=None)):
        log_results(TASK, "A1", name, lang, config, {"f1": f})
    return res


def save_probs(path, df: pd.DataFrame, probs: np.ndarray) -> None:
    out = df[["id", "label"]].copy()
    out["pred"] = [LABELS[i] for i in probs.argmax(1)]
    out[LABELS] = probs.round(5)
    out.to_csv(path, index=False)


def train_one(kind: str, data: dict, smoke: bool) -> None:
    m = build(kind)
    t0 = time.perf_counter()
    m.fit(data["train"]["text"], data["train"]["label"])
    fit_s = time.perf_counter() - t0
    t = m.calibrate(data["valid"]["text"], data["valid"]["label"])
    pv = m.predict_proba(data["valid"]["text"])
    pt = m.predict_proba(data["test"]["text"])
    valid_res = scores(data["valid"]["label"], [LABELS[i] for i in pv.argmax(1)])
    test_pred = [LABELS[i] for i in pt.argmax(1)]
    if smoke:
        res = scores(data["test"]["label"], test_pred)
        print(f"[smoke] {m.name}: test acc {res['accuracy']:.3f} macroF1 {res['macro_f1']:.3f}, nothing saved")
        return
    res = log_a1(m.name, data["test"]["label"], test_pred)
    out = MODELS_DIR / m.name
    m.save(out, train_rows=len(data["train"]), fit_seconds=round(fit_s, 1),
           valid_accuracy=round(valid_res["accuracy"], 4), valid_macro_f1=round(valid_res["macro_f1"], 4))
    save_probs(out / "valid_probs.csv", data["valid"], pv)
    save_probs(out / "test_probs.csv", data["test"], pt)
    print(f"{m.name:<22} valid macroF1 {valid_res['macro_f1']:.4f} | test acc {res['accuracy']:.4f}  "
          f"macroF1 {res['macro_f1']:.4f} | T={t:.3f} | fit {fit_s:.0f}s -> {out.relative_to(MODELS_DIR.parents[2])}")


def select() -> None:
    rows = []
    for d in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for fname in ("lid_config.json", "config.json"):
            cfg = json.loads((d / fname).read_text(encoding="utf-8")) if (d / fname).exists() else {}
            if "valid_macro_f1" in cfg:
                rows.append((cfg["valid_macro_f1"], d.name))
                break
    if not rows:
        raise SystemExit("no trained models in models/task1/sentence/, run --model first")
    for f, name in sorted(rows, reverse=True):
        print(f"  {name:<22} valid macroF1 {f:.4f}")
    best = max(rows)[1]
    (MODELS_DIR / "best.json").write_text(json.dumps({"name": best}) + "\n", encoding="utf-8")
    print(f"best.json -> {best}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["svm", "nb", "fasttext", "all"])
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="40 rows per class, no logging, nothing saved")
    args = ap.parse_args()
    if args.model:
        data = load_splits(args.smoke)
        for kind in (["svm", "nb", "fasttext"] if args.model == "all" else [args.model]):
            train_one(kind, data, args.smoke)
    if args.select:
        select()


if __name__ == "__main__":
    main()
