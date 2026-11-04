"""Build the Task 3 datasets (project-spec.md section 6.3).

Usage: python -m src.task3_sentiment.prepare_data

Writes data/processed/sentiment/:
    nusawrites-{lang}-{split}.csv  id, ind_text, tgt_text, label   (2 classes)
    nusax-{lang}-{split}.csv       id, text, label                 (3 classes)

The C-ind / C-local / C-mix variants are views of the NusaWrites triplets,
picked by variant_frame(). Splits follow nusa_kalimat-senti, never the MT split.
"""

import pandas as pd

from src.data.config import CORE_LANGS, EXTRA_LANGS, NUSAX_NAMES, PROCESSED, RAW, SPLITS, nusawrites_path

OUT = PROCESSED / "sentiment"
LANGS = CORE_LANGS + EXTRA_LANGS
VARIANTS = ("C-ind", "C-local", "C-mix")


def load(lang: str, split: str, dataset: str = "nusawrites") -> pd.DataFrame:
    return pd.read_csv(OUT / f"{dataset}-{lang}-{split}.csv")


def variant_frame(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Return id, text, label for one training variant of a triplet frame."""
    ind = df[["id", "ind_text", "label"]].rename(columns={"ind_text": "text"})
    loc = df[["id", "tgt_text", "label"]].rename(columns={"tgt_text": "text"})
    if variant == "C-ind":
        return ind
    if variant == "C-local":
        return loc
    if variant == "C-mix":
        return pd.concat([ind, loc], ignore_index=True)
    raise ValueError(f"variant must be one of {VARIANTS}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for lang in LANGS:
        mt = pd.concat(pd.read_csv(nusawrites_path("mt", lang, s)) for s in SPLITS)[["id", "ind_text"]]
        for s in SPLITS:
            senti = pd.read_csv(nusawrites_path("senti", lang, s))
            df = senti.merge(mt, on="id", how="inner").rename(columns={"text": "tgt_text"})
            if len(df) != len(senti):
                raise RuntimeError(f"{lang}-{s}: {len(senti) - len(df)} senti ids missing from MT")
            df[["id", "ind_text", "tgt_text", "label"]].to_csv(OUT / f"nusawrites-{lang}-{s}.csv", index=False)
            rows.append(("nusawrites", lang, s, len(df)))

    for lang, name in NUSAX_NAMES.items():
        for s in SPLITS:
            df = pd.read_csv(RAW / f"nusax-senti-{name}-{s}.csv")
            df[["id", "text", "label"]].to_csv(OUT / f"nusax-{lang}-{s}.csv", index=False)
            rows.append(("nusax", lang, s, len(df)))

    rep = pd.DataFrame(rows, columns=["dataset", "lang", "split", "rows"])
    print(rep.pivot_table(index=["dataset", "lang"], columns="split", values="rows")[SPLITS].to_string())


if __name__ == "__main__":
    main()
