"""Task 1 - Language Identification. Owner: Orang A (13523113).

Contract: project-spec.md section 4.2.

STUB: returns heuristic values so demo.py and the pipeline can be tested
before the real model exists. Replace the body of predict() once
models/task1/ is trained; keep the signature and output keys unchanged.
"""

import re

IS_STUB = True

LANGS = ["abs", "bew", "bhp", "btk", "jav", "mad", "mak", "min", "mui", "rej", "sun", "ind"]

# tiny hand-picked word list, only so the stub can tell jav from ind
_JAV_HINTS = {"ujunge", "ngilang", "yo", "podo", "wae", "ora", "iki", "kuwi", "aku", "kowe", "opo", "ono", "tenan"}
_OTHER = re.compile(r"^(\d+|https?://\S+|@\w+|\W+|min)$")


def _token_lang(tok: str) -> str:
    t = tok.lower()
    if _OTHER.match(t):
        return "other"
    return "jav" if t in _JAV_HINTS else "ind"


def predict(text: str) -> dict:
    tokens = text.split()
    token_langs = [[t, _token_lang(t)] for t in tokens]
    n = max(len(tokens), 1)
    mix_ratio = {k: round(sum(1 for _, l in token_langs if l == k) / n, 2) for k in ("jav", "ind", "other")}

    lang = "jav" if mix_ratio["jav"] > mix_ratio["ind"] else "ind"
    conf = round(max(mix_ratio["jav"], mix_ratio["ind"]), 2)
    other = "ind" if lang == "jav" else "jav"
    return {
        "lang": lang,
        "confidence": conf,
        "top3": [[lang, conf], [other, round(1 - conf, 2)], ["sun", 0.0]],
        "is_mixed": max(mix_ratio["jav"], mix_ratio["ind"]) < 0.8,  # threshold to be set by experiment A8
        "token_langs": token_langs,
        "mix_ratio": mix_ratio,
    }
