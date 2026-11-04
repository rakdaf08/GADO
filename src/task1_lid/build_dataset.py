"""Build the 12-class sentence-level LID dataset (project-spec.md section 4.3).

Usage: python -m src.task1_lid.build_dataset

Reads the leak-free MT splits in data/processed/mt/ and writes
data/processed/lid/{split}.csv with columns id, text, label:
    tgt_text -> label = its language
    ind_text -> label = ind, kept once per id

The same id can sit in different MT splits for different languages (2,617 ids
do). Its Indonesian sentence goes to the most held-out of those splits
(test > valid > train) so no ind test sentence is also seen in training.
"""

import pandas as pd

from src.data.config import NUSAWRITES_LANGS, PROCESSED, SPLITS

OUT = PROCESSED / "lid"
_RANK = {"train": 0, "valid": 1, "test": 2}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for lang in NUSAWRITES_LANGS:
        for s in SPLITS:
            df = pd.read_csv(PROCESSED / "mt" / f"{lang}-{s}.csv")
            frames.append(df.assign(lang=lang, split=s))
    mt = pd.concat(frames, ignore_index=True)

    local = mt[["id", "tgt_text", "lang", "split"]].rename(columns={"tgt_text": "text", "lang": "label"})
    local["id"] = local["id"] + "-" + local["label"]

    ind = mt[["id", "ind_text", "split"]].rename(columns={"ind_text": "text"})
    ind = (ind.assign(rank=ind["split"].map(_RANK))
              .sort_values("rank", ascending=False)
              .drop_duplicates("id")
              .drop(columns="rank"))
    ind = ind.assign(label="ind", id=ind["id"] + "-ind")

    data = pd.concat([local, ind], ignore_index=True)
    data = data[data["text"].fillna("").str.strip().str.len() > 0]
    for s in SPLITS:
        data[data.split == s][["id", "text", "label"]].to_csv(OUT / f"{s}.csv", index=False)

    counts = data.pivot_table(index="label", columns="split", values="id", aggfunc="count")[SPLITS]
    counts.loc["TOTAL"] = counts.sum()
    print(counts.to_string())


if __name__ == "__main__":
    main()
