"""Build the shared leak-free splits (project-spec.md section 3).

Usage: python -m src.data.build_splits

Writes:
    data/processed/holdout_ids.txt        senti valid+test ids of the end-to-end languages
    data/processed/mt/{lang}-{split}.csv  NusaWrites MT, train with holdout ids removed
    data/processed/split_report.csv       rows kept / dropped per language and split

Every model that sees NusaWrites MT text (MT, and LID which is built from the
same parallel corpus) must train on data/processed/mt/, never on data/raw/.

Why the holdout covers only jav/sun/min/mad/btk: ids are shared across all
NusaWrites languages, and these five have identical senti splits (1,648
valid+test ids). End-to-end evaluation only runs on them. Adding the four
small languages' holdouts would cut every large language's train set from
5,452 to 4,334 rows to protect test sentences that are never evaluated.
"""

import pandas as pd

from src.data.config import CORE_LANGS, EXTRA_LANGS, NUSAWRITES_LANGS, PROCESSED, SPLITS, nusawrites_path

E2E_LANGS = CORE_LANGS + EXTRA_LANGS


def build_holdout() -> set[str]:
    per_lang = {}
    for lang in E2E_LANGS:
        per_lang[lang] = set().union(*(set(pd.read_csv(nusawrites_path("senti", lang, s))["id"])
                                       for s in ("valid", "test")))
    holdout = set().union(*per_lang.values())
    if any(ids != holdout for ids in per_lang.values()):
        print("warning: senti valid/test ids differ between end-to-end languages; using their union")
    return holdout


def main() -> None:
    out_dir = PROCESSED / "mt"
    out_dir.mkdir(parents=True, exist_ok=True)

    holdout = build_holdout()
    (PROCESSED / "holdout_ids.txt").write_text("\n".join(sorted(holdout)) + "\n", encoding="utf-8")

    report = []
    for lang in NUSAWRITES_LANGS:
        for s in SPLITS:
            df = pd.read_csv(nusawrites_path("mt", lang, s))
            n = len(df)
            if s == "train":
                df = df[~df["id"].isin(holdout)]
            df.to_csv(out_dir / f"{lang}-{s}.csv", index=False)
            report.append((lang, s, n, len(df), n - len(df)))

    rep = pd.DataFrame(report, columns=["lang", "split", "rows_raw", "rows_out", "dropped"])
    rep.to_csv(PROCESSED / "split_report.csv", index=False)
    print(f"holdout_ids.txt: {len(holdout)} ids")
    print(rep.pivot(index="lang", columns="split", values="rows_out")[SPLITS].to_string())
    train = rep[rep.split == "train"]
    print(f"\nmt train: {train.rows_raw.sum()} -> {train.rows_out.sum()} rows ({train.dropped.sum()} holdout ids dropped)")


if __name__ == "__main__":
    main()
