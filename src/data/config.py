"""Shared paths and language lists for the data pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

SPLITS = ["train", "valid", "test"]

# all NusaWrites nusa_kalimat languages (LID uses every one of them)
NUSAWRITES_LANGS = ["abs", "bew", "bhp", "btk", "jav", "mad", "mak", "min", "mui", "rej", "sun"]
CORE_LANGS = ["jav", "sun", "min"]
EXTRA_LANGS = ["mad", "btk"]

# NusaWrites code -> NusaX folder / lexicon name
NUSAX_NAMES = {"ind": "indonesian", "jav": "javanese", "sun": "sundanese", "min": "minangkabau",
               "mad": "madurese", "btk": "toba_batak"}

SEED = 42


def nusawrites_path(task: str, lang: str, split: str) -> Path:
    return RAW / f"nusa_kalimat-{task}-{lang}-{split}.csv"
