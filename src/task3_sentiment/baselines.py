"""Task 3 baselines: majority class and TF-IDF + Logistic Regression (spec 6.4)."""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from src.common.results import SEED, log_results
from src.data.config import CORE_LANGS, EXTRA_LANGS
from src.task3_sentiment.prepare_data import VARIANTS, load, variant_frame
from src.task3_sentiment.train import oversample

TASK = "task3"
NW_LANGS = CORE_LANGS + EXTRA_LANGS


def models() -> dict:
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "tfidf-logreg": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)),
    }


def score(model, train, test) -> dict:
    model.fit(train["text"], train["label"])
    pred = model.predict(test["text"])
    return {"accuracy": accuracy_score(test["label"], pred),
            "macro_f1": f1_score(test["label"], pred, average="macro")}


def main() -> None:
    lines = []

    # ind_text is the same for every language, so C-ind runs once and is logged as lang=ind
    for lang in CORE_LANGS:
        tr, te = load(lang, "train"), load(lang, "test")
        for variant in VARIANTS:
            if variant == "C-ind" and lang != CORE_LANGS[0]:
                continue
            test_view = variant_frame(te, "C-ind" if variant == "C-ind" else "C-local")
            row_lang = "ind" if variant == "C-ind" else lang
            for name, m in models().items():
                res = score(m, variant_frame(tr, variant), test_view)
                log_results(TASK, "C3", name, row_lang, variant, res)
                if variant in ("C-local", "C-ind"):
                    log_results(TASK, "C1", name, row_lang, f"2class-{variant}", res)
                lines.append(("2class", variant, row_lang, name, res))

    # C2: NusaX 3 classes
    for lang in ["ind"] + CORE_LANGS:
        tr, te = load(lang, "train", "nusax"), load(lang, "test", "nusax")
        for name, m in models().items():
            res = score(m, tr, te)
            log_results(TASK, "C2", name, lang, "3class-nusax", res)
            lines.append(("3class", "nusax", lang, name, res))

    # C4: imbalance handling for TF-IDF on C-ind (the transformers are in experiments.py)
    tr, te = variant_frame(load("jav", "train"), "C-ind"), variant_frame(load("jav", "test"), "C-ind")
    for imb in ("none", "weight", "oversample"):
        fit = oversample(tr, SEED) if imb == "oversample" else tr
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True),
                          LogisticRegression(class_weight="balanced" if imb == "weight" else None,
                                             max_iter=2000, random_state=SEED))
        res = score(m, fit, te)
        log_results(TASK, "C4", "tfidf-logreg", "ind", f"C-ind-{imb}", res)
        lines.append(("2class", f"C4-{imb}", "ind", "tfidf-logreg", res))

    # C7: C-local model of one language tested on every language
    for src in NW_LANGS:
        m = models()["tfidf-logreg"].fit(variant_frame(load(src, "train"), "C-local").text, load(src, "train").label)
        for tgt in NW_LANGS:
            test = variant_frame(load(tgt, "test"), "C-local")
            pred = m.predict(test.text)
            res = {"accuracy": accuracy_score(test.label, pred), "macro_f1": f1_score(test.label, pred, average="macro")}
            log_results(TASK, "C7", "tfidf-logreg", tgt, f"src={src}", res)

    print(f"{'config':<8}{'variant':<9}{'lang':<6}{'model':<14}{'acc':>7}{'macroF1':>9}")
    for cfg, variant, lang, name, r in lines:
        print(f"{cfg:<8}{variant:<9}{lang:<6}{name:<14}{r['accuracy']:>7.3f}{r['macro_f1']:>9.3f}")


if __name__ == "__main__":
    main()
