"""Named Task 3 datasets, each an id/text/label frame."""

from functools import lru_cache

import pandas as pd

from src.data.config import PROCESSED
from src.task3_sentiment.prepare_data import load

NW_LANGS = ["jav", "sun", "min", "mad", "btk"]
NX_LANGS = ["ind"] + NW_LANGS


@lru_cache(maxsize=None)
def _get(name: str) -> pd.DataFrame:
    parts = name.split("-")
    if parts[0] == "cm":
        col = {"mix": "jav_text", "ind": "ind_text"}[parts[1]]
        df = pd.read_csv(PROCESSED / "codemix_jv_id.csv")
        return df[["id", col, "label"]].rename(columns={col: "text"})
    src, lang, split = parts
    if src == "nw":
        df = load("jav" if lang == "ind" else lang, split)
        col = "ind_text" if lang == "ind" else "tgt_text"
        return df[["id", col, "label"]].rename(columns={col: "text"})
    if src == "nx":
        return load(lang, split, "nusax")[["id", "text", "label"]]
    raise KeyError(name)


def get(name: str) -> pd.DataFrame:
    df = _get(name).copy()
    df["text"] = df["text"].fillna("").astype(str)
    return df


def lang_of(name: str) -> str:
    """Language tag used in results rows; code-mixed text is tagged 'mix'."""
    return name.split("-")[1]
