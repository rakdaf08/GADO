"""Evaluation sets shared by evaluate.py and nusabert.py."""

import pandas as pd

from src.data.clean import LEVELS, clean_text
from src.data.config import PROCESSED, RAW


def _idb() -> pd.DataFrame:
    df = pd.read_excel(RAW / "identifikasi_bahasa.xlsx")
    df["label"] = df["label"].map({"Jawa": "jav", "Indo": "ind", "Ambon": "abs"})
    df = df[df["label"].isin(["jav", "ind"])].copy()
    df["raw"] = df["cleanText"].astype(str)
    df["full"] = df["raw"].map(clean_text)
    df = df[df["full"].str.len() > 0].drop_duplicates(["full", "label"])
    df["id"] = [f"idb-{i}" for i in df.index]
    return df


def _codemix() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "codemix_jv_id.csv")
    return df.assign(raw=df["jav_text_raw"].astype(str), label="jav")


def eval_sets(keys=None) -> dict[str, pd.DataFrame]:
    out = {}
    want = lambda k: keys is None or k in keys
    for s in ("valid", "test"):
        if want(s):
            out[s] = pd.read_csv(PROCESSED / "lid" / f"{s}.csv")[["id", "text", "label"]]
    for name, loader in (("idb", _idb), ("codemix", _codemix)):
        if not any(want(f"{name}-{lv}") for lv in LEVELS):
            continue
        base = loader()
        for lv in LEVELS:
            if want(f"{name}-{lv}"):
                text = base["raw"] if lv == "raw" else base["raw"].map(lambda t: clean_text(t, lv))
                out[f"{name}-{lv}"] = pd.DataFrame({"id": base["id"].values, "text": text.fillna("").values,
                                                    "label": base["label"].values})
    return out
