"""GADO end-to-end pipeline: LID -> MT -> Sentiment. Owner: Orang C (13523018)."""

import json
import time

from src.data.config import ROOT
from src.task1_lid.predict import predict as identify
from src.task2_mt.predict import SUPPORTED_LANGS, translate
from src.task3_sentiment.predict import classify

_THRESHOLDS = ROOT / "results" / "task1_thresholds.json"
# calibrated in experiment A8
LID_CONF_THRESHOLD = json.loads(_THRESHOLDS.read_text(encoding="utf-8"))["confidence"] if _THRESHOLDS.exists() else 0.65


def run(text: str, lang: str | None = None) -> dict:
    """Run the full pipeline. Pass `lang` to skip LID (configuration E2)."""
    start = time.perf_counter()
    warnings = []

    lid = None
    if lang is None:
        lid = identify(text)
        lang = lid["lang"]
        if lid["confidence"] < LID_CONF_THRESHOLD:
            warnings.append(f"LID confidence {lid['confidence']:.2f} below {LID_CONF_THRESHOLD}, using top-1 '{lang}'")

    mt = None
    if lang == "ind":
        sent = classify(text, lang="ind")
        route = "ind -> sentiment"
    elif lang in SUPPORTED_LANGS:
        mt = translate(text, lang)
        sent = classify(mt["translation"], lang="ind")
        route = f"{lang} -> MT -> sentiment"
    else:
        warnings.append(f"'{lang}' not supported by MT, classifying local text directly (C-local)")
        sent = classify(text, lang=lang)
        route = f"{lang} -> sentiment (direct)"

    return {
        "text": text,
        "lang": lang,
        "lid": lid,
        "mt": mt,
        "sentiment": sent,
        "route": route,
        "warnings": warnings,
        "elapsed_s": round(time.perf_counter() - start, 3),
    }


def run_direct(text: str, lang: str) -> dict:
    """Classify local-language text without translation (configuration E3)."""
    return classify(text, lang=lang)
