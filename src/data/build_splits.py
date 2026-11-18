"""Build the shared leak-free splits (project-spec.md section 3)."""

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
    print(f"\nmt train: {train.rows_raw.sum()} to {train.rows_out.sum()} rows ({train.dropped.sum()} holdout ids dropped)")


if __name__ == "__main__":
    main()
