"""Task 3 baselines: majority class and TF-IDF + Logistic Regression (spec 6.4).

Usage: python -m src.task3_sentiment.baselines

Experiments logged to results/task3_results.csv:
    C1  2 classes, NusaWrites, per language, variant C-local (C-ind for lang=ind)
    C2  3 classes, NusaX, per language
    C3  C-ind vs C-local vs C-mix, per language (2 classes)

All scores are on the test split; models are fit on train only.
"""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from src.common.results import SEED, log_results
from src.data.config import CORE_LANGS
from src.task3_sentiment.prepare_data import VARIANTS, load, variant_frame

TASK = "task3"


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

    # C1 + C3: NusaWrites 2 classes. Test text follows the variant (C-mix is tested on local text,
    # the input it would see without translation). ind_text is identical across languages, so
    # C-ind is one experiment, logged once as lang=ind.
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

    print(f"{'config':<8}{'variant':<9}{'lang':<6}{'model':<14}{'acc':>7}{'macroF1':>9}")
    for cfg, variant, lang, name, r in lines:
        print(f"{cfg:<8}{variant:<9}{lang:<6}{name:<14}{r['accuracy']:>7.3f}{r['macro_f1']:>9.3f}")


if __name__ == "__main__":
    main()
