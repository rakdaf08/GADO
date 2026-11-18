"""Task 1 - Language Identification. Owner: Orang A (13523113).

Contract: project-spec.md section 4.2.

    from src.task1_lid.predict import predict
    predict("tapi ujunge ngilang yo podo wae min")

Sentence model: whatever models/task1/sentence/best.json names (picked on valid
macro-F1 by `python -m src.task1_lid.train --select`). Token model:
models/task1/token/best.json (`python -m src.task1_lid.train_token --select`).
Override with GADO_LID_MODEL_DIR / GADO_LID_TOKEN_DIR.

The token model only knows jav / ind / other, so token_langs and is_mixed are
meaningful for Javanese-Indonesian text; for the other ten languages the local
words still come out as "jav".
"""

import json
import os
from functools import lru_cache
from pathlib import Path

from src.data.config import ROOT
from src.task1_lid.sentence import LABELS, MODELS_DIR, load
from src.task1_lid.tokens import TOKEN_MODELS_DIR, Lexicon, tokenize

IS_STUB = False

LANGS = ["abs", "bew", "bhp", "btk", "jav", "mad", "mak", "min", "mui", "rej", "sun", "ind"]

# is_mixed when the dominant language has less than this share of jav/ind tokens (A8)
_THRESHOLDS = ROOT / "results" / "task1_thresholds.json"
MIX_THRESHOLD = json.loads(_THRESHOLDS.read_text(encoding="utf-8"))["is_mixed"] if _THRESHOLDS.exists() else 0.8

_HOWTO = "train it first: python -m src.task1_lid.train --model svm --select"


def _resolve(env: str, base: Path, default: str) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env])
    best = base / "best.json"
    name = json.loads(best.read_text(encoding="utf-8"))["name"] if best.exists() else default
    return base / name


@lru_cache(maxsize=1)
def sentence_model():
    d = _resolve("GADO_LID_MODEL_DIR", MODELS_DIR, "char-tfidf-linearsvc")
    if not d.is_dir():
        raise FileNotFoundError(f"No LID sentence model in {d}; {_HOWTO}")
    return load(d)


@lru_cache(maxsize=1)
def token_model():
    d = _resolve("GADO_LID_TOKEN_DIR", TOKEN_MODELS_DIR, "lexicon-nusax+corpus")
    if not (d / "config.json").exists() and not (d / "lid_config.json").exists():
        raise FileNotFoundError(f"No LID token model in {d}; train it first: "
                                "python -m src.task1_lid.train_token --model lexicon --select")
    if (d / "lexicon.json").exists():
        return Lexicon.load(d)
    if (d / "model.joblib").exists():
        import joblib
        from src.task1_lid.train_token import word_features
        crf = joblib.load(d / "model.joblib")
        return _Wrap(lambda sents: crf.predict([[word_features(s, i) for i in range(len(s))] for s in sents]))
    raise ValueError(f"token model in {d} is not supported by predict.py")


class _Wrap:
    def __init__(self, fn):
        self.predict = fn


def predict(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    probs = sentence_model().predict_proba([text])[0]
    order = probs.argsort()[::-1]
    top3 = [[LABELS[i], round(float(probs[i]), 4)] for i in order[:3]]

    tokens = tokenize(text)
    labels = token_model().predict([tokens])[0] if tokens else []
    n = max(len(tokens), 1)
    mix_ratio = {k: round(labels.count(k) / n, 2) for k in ("jav", "ind", "other")}
    lang_tokens = labels.count("jav") + labels.count("ind")
    dominant = max(labels.count("jav"), labels.count("ind")) / lang_tokens if lang_tokens else 1.0

    return {
        "lang": top3[0][0],
        "confidence": top3[0][1],
        "top3": top3,
        "is_mixed": bool(lang_tokens >= 2 and dominant < MIX_THRESHOLD),
        "token_langs": [[t, l] for t, l in zip(tokens, labels)],
        "mix_ratio": mix_ratio,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    print(json.dumps(predict(ap.parse_args().text), indent=2, ensure_ascii=False))
