"""Re-check every dataset number quoted in project-spec.md (section 2.2, 3 and Lampiran A).

Usage: python -m src.data.verify
Exits non-zero if any number does not match.
"""

import collections

import pandas as pd

from src.data.config import NUSAWRITES_LANGS, NUSAX_NAMES, RAW, SPLITS, nusawrites_path

checks = []


def check(name: str, expected, actual) -> None:
    checks.append((name, expected, actual, expected == actual))


def nusawrites() -> None:
    total = sum(len(pd.read_csv(nusawrites_path("mt", l, s))) for l in NUSAWRITES_LANGS for s in SPLITS)
    check("NusaWrites mt: total parallel pairs", 72444, total)
    check("NusaWrites mt jav: train/valid/test",
          (6600, 849, 2000), tuple(len(pd.read_csv(nusawrites_path("mt", "jav", s))) for s in SPLITS))
    check("NusaWrites mt abs: train/valid/test",
          (1000, 174, 400), tuple(len(pd.read_csv(nusawrites_path("mt", "abs", s))) for s in SPLITS))

    senti_total = sum(len(pd.read_csv(nusawrites_path("senti", l, s))) for l in NUSAWRITES_LANGS for s in SPLITS)
    check("NusaWrites senti: total rows", 38713, senti_total)

    # Lampiran A.1
    for lang in ["jav", "sun", "min", "mad"]:
        df = pd.concat(pd.read_csv(nusawrites_path("senti", lang, s)) for s in SPLITS)
        check(f"senti {lang}: rows, labels", (5048, {"negative": 3562, "positive": 1486}),
              (len(df), df["label"].value_counts().to_dict()))

    # Lampiran A.2 / A.3 and the 100% id join claim of section 6.3
    for lang in ["jav", "sun", "min", "mad"]:
        mt = {i: s for s in SPLITS for i in pd.read_csv(nusawrites_path("mt", lang, s))["id"]}
        se = {i: s for s in SPLITS for i in pd.read_csv(nusawrites_path("senti", lang, s))["id"]}
        xtab = collections.Counter((se[i], mt[i]) for i in set(mt) & set(se))
        check(f"senti/mt join {lang}: senti ids found in mt", 5048, len(set(mt) & set(se)))
        check(f"leak {lang}: senti-test in mt-train", 829, xtab[("test", "train")])
        holdout = {i for i, s in se.items() if s in ("valid", "test")}
        train = pd.read_csv(nusawrites_path("mt", lang, "train"))
        check(f"clean mt-train {lang}: 6600 -> 5452", 5452, int((~train["id"].isin(holdout)).sum()))


def nusax() -> None:
    df = pd.read_csv(RAW / "nusax-senti-javanese-train.csv")
    check("NusaX senti jav train labels", {"negative": 192, "neutral": 119, "positive": 189},
          df["label"].value_counts().to_dict())
    check("NusaX senti jav train/valid/test",
          (500, 100, 400), tuple(len(pd.read_csv(RAW / f"nusax-senti-javanese-{s}.csv")) for s in SPLITS))
    check("NusaX mt train/valid/test",
          (500, 100, 400), tuple(len(pd.read_csv(RAW / f"nusax-mt-{s}.csv")) for s in SPLITS))

    # Lampiran A.4: senti rows line up with mt rows, and labels agree across languages
    misaligned, label_mismatch = 0, 0
    for s in SPLITS:
        mt = pd.read_csv(RAW / f"nusax-mt-{s}.csv")
        ind = pd.read_csv(RAW / f"nusax-senti-indonesian-{s}.csv")
        misaligned += int((ind["text"].str.strip().values != mt["indonesian"].str.strip().values).sum())
        for name in NUSAX_NAMES.values():
            other = pd.read_csv(RAW / f"nusax-senti-{name}-{s}.csv")
            label_mismatch += int((other["label"].values != ind["label"].values).sum())
    check("NusaX senti vs mt: misaligned rows (ind text)", 0, misaligned)
    check("NusaX senti: label mismatches across languages", 0, label_mismatch)

    # Lampiran A.5
    errors = []
    for s in SPLITS:
        mt = pd.read_csv(RAW / f"nusax-mt-{s}.csv")
        for col in mt.columns:
            errors += [col] * int((mt[col].astype(str).str.strip() == "#ERROR!").sum())
    check("NusaX mt: '#ERROR!' cells", ["sundanese", "buginese"], sorted(errors, reverse=True))


def external() -> None:
    cm = pd.read_csv(RAW / "codemix_jv_id.csv")
    check("code_mixed_jv_id: rows, labels", (977, {0: 696, 1: 146, -1: 135}),
          (len(cm), cm.iloc[:, 1].value_counts().to_dict()))
    idb = pd.read_excel(RAW / "identifikasi_bahasa.xlsx")
    check("identifikasi_bahasa: rows, labels", (56445, {"Jawa": 44109, "Indo": 10044, "Ambon": 2292}),
          (len(idb), idb["label"].value_counts().to_dict()))


def main() -> None:
    nusawrites()
    nusax()
    external()
    width = max(len(c[0]) for c in checks)
    for name, expected, actual, ok in checks:
        line = f"{'PASS' if ok else 'FAIL'}  {name:<{width}}"
        print(line if ok else f"{line}  expected {expected}, got {actual}")
    failed = sum(not c[3] for c in checks)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
