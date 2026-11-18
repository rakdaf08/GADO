"""Task 1 sentence-level LID baselines (project-spec.md section 4.4, experiment A1).

Usage: python -m src.task1_lid.baselines

Models: majority class, TF-IDF char_wb 2-5 + LinearSVC, TF-IDF char_wb 2-5 + Multinomial NB.
Scores on data/processed/lid/test.csv are logged to results/task1_results.csv,
overall and per class (F1). fastText is in train.py, NusaBERT in nusabert.py.
"""

import time

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.common.results import SEED, log_results
from src.data.config import PROCESSED

TASK = "task1"


def char_tfidf(ngram: tuple = (2, 5)) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(ngram), min_df=2, lowercase=True, sublinear_tf=True)


def models() -> dict:
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "char-tfidf-linearsvc": make_pipeline(char_tfidf(), LinearSVC(C=1.0, random_state=SEED)),
        "char-tfidf-nb": make_pipeline(char_tfidf(), MultinomialNB(alpha=0.01)),
    }


def main() -> None:
    train = pd.read_csv(PROCESSED / "lid" / "train.csv")
    test = pd.read_csv(PROCESSED / "lid" / "test.csv")
    labels = sorted(train["label"].unique())

    print(f"train {len(train)}  test {len(test)}  classes {len(labels)}\n")
    per_class = {}
    for name, m in models().items():
        t0 = time.perf_counter()
        m.fit(train["text"], train["label"])
        pred = m.predict(test["text"])
        res = {"accuracy": accuracy_score(test["label"], pred),
               "macro_f1": f1_score(test["label"], pred, average="macro")}
        log_results(TASK, "A1", name, "all", "sentence-12class", res)
        f1s = f1_score(test["label"], pred, labels=labels, average=None)
        for lang, f in zip(labels, f1s):
            log_results(TASK, "A1", name, lang, "sentence-12class", {"f1": f})
        per_class[name] = f1s
        print(f"{name:<22} acc {res['accuracy']:.3f}  macroF1 {res['macro_f1']:.3f}  ({time.perf_counter() - t0:.0f}s)")

    print("\nper-class F1")
    print(pd.DataFrame(per_class, index=labels).round(3).to_string())


if __name__ == "__main__":
    main()
