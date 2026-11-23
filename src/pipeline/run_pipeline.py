import json
import time

from src.data.config import ROOT
from src.task1_lid.predict import predict as identify
from src.task2_mt.predict import SUPPORTED_LANGS, translate
from src.task3_sentiment.predict import classify, supports, trained_langs

_THRESHOLDS = ROOT / "results" / "task1_thresholds.json"
# Ambang confidence dari hasil kalibrasi.
LID_CONF_THRESHOLD = json.loads(_THRESHOLDS.read_text(encoding="utf-8"))["confidence"] if _THRESHOLDS.exists() else 0.65


def supported_langs() -> list[str]:
    """Bahasa yang bisa dijawab sentimennya, diturunkan dari data latih model."""
    return sorted({"ind"} | set(trained_langs("C-local")))


def run(text: str, lang: str | None = None, *, sentiment_classes: int = 2) -> dict:
    """Sentimen tiga kelas memakai teks Indonesia atau hasil MT; bahasa lain memakai dua kelas."""
    if sentiment_classes not in (2, 3):
        raise ValueError("sentiment_classes must be 2 or 3")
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
        sent = classify(text, lang="ind", classes=sentiment_classes)
        route = "ind -> sentiment"
    elif lang in SUPPORTED_LANGS:
        mt = translate(text, lang)
        sent = classify(mt["translation"], lang="ind", classes=sentiment_classes)
        route = f"{lang} -> MT -> sentiment"
    elif not supports(lang):
        # LID mengenali 12 bahasa, model sentimen hanya dilatih untuk sebagian.
        warnings.append(f"Bahasa '{lang}' dikenali, tetapi belum ada model sentimen yang dilatih "
                        f"untuknya. Bahasa yang didukung: {', '.join(supported_langs())}.")
        sent = None
        route = f"{lang} -> sentiment unsupported"
    else:
        warnings.append(f"'{lang}' not supported by MT, classifying local text directly (C-local)")
        if sentiment_classes == 3:
            warnings.append(f"Model sentimen langsung untuk bahasa '{lang}' hanya memiliki 2 kelas "
                            "(negatif dan positif); netral belum tersedia.")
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
    return classify(text, lang=lang)
