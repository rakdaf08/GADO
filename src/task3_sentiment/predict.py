import json
import os
from functools import lru_cache
from pathlib import Path

from src.data.config import ROOT

IS_STUB = False
LABELS = ["negative", "positive"]
CANDIDATES = {
    "C-ind": ["cind-indobert", "cind-nusabert"],
    "C-local": ["multi5-nusabert"],
    "3class": ["nx-indobert-ind", "nx-nusabert-ind",
               *(f"nx-{m}-ind-ep20-lr{lr}" for m in ("indobert", "nusabert") for lr in ("2e-05", "5e-05"))],
}


TEMPERATURES = ROOT / "results" / "task3_temperatures.json"


def model_dir() -> Path:
    return Path(os.environ.get("GADO_SENTI_MODEL_DIR", ROOT / "models" / "task3"))


def load_temperatures() -> dict:
    """Suhu hasil kalibrasi per nama model; kosong berarti belum dikalibrasi."""
    if not TEMPERATURES.is_file():
        return {}
    return json.loads(TEMPERATURES.read_text(encoding="utf-8")).get("models", {})


def temperature_of(name: str) -> float:
    return float(load_temperatures().get(name, {}).get("temperature", 1.0))


@lru_cache(maxsize=4)
def trained_langs(role: str) -> frozenset:
    """Bahasa yang benar-benar ada di data latih model untuk peran ini."""
    cfg = json.loads((pick(role) / "run_config.json").read_text(encoding="utf-8"))["run"]
    return frozenset(name.split("-")[1] for name in cfg["train"])


def supports(lang: str, classes: int = 2) -> bool:
    """True kalau ada model sentimen yang memang dilatih untuk bahasa ini."""
    if lang == "ind":
        return True
    if classes == 3:
        return False
    return lang in trained_langs("C-local")


def _valid_f1(path: Path) -> float:
    hist = json.loads((path / "run_config.json").read_text(encoding="utf-8")).get("history", [])
    return max((h.get("valid_macro_f1", -1) for h in hist), default=-1)


def pick(role: str) -> Path:
    found = [model_dir() / n for n in CANDIDATES[role] if (model_dir() / n / "run_config.json").is_file()]
    if not found:
        raise FileNotFoundError(f"No {role} sentiment model in {model_dir()} (expected one of {CANDIDATES[role]}). "
                                "Download the Kaggle output or set GADO_SENTI_MODEL_DIR.")
    return max(found, key=_valid_f1)


@lru_cache(maxsize=3)
def load(role: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = pick(role)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().eval()
    if torch.cuda.is_available():
        model.to("cuda")
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return model, tok, labels, path.name, temperature_of(path.name)


def classify(text: str, lang: str = "ind", classes: int = 2) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    if classes == 3 and lang != "ind":
        raise ValueError("the 3-class model only reads Indonesian; translate first")
    role = "3class" if classes == 3 else ("C-ind" if lang == "ind" else "C-local")
    model, tok, labels, name, t = load(role)
    from src.common.calibration import softmax
    from src.task3_sentiment.train import predict_logits
    p = softmax(predict_logits(model, tok, [text]), t)[0]
    probs = {l: round(float(v), 4) for l, v in zip(labels, p)}
    label = max(probs, key=probs.get)
    return {"label": label, "confidence": probs[label], "probs": probs, "model": name,
            "temperature": round(t, 4)}


def classify_batch(texts: list[str], lang: str = "ind", classes: int = 2) -> list[dict]:
    role = "3class" if classes == 3 else ("C-ind" if lang == "ind" else "C-local")
    model, tok, labels, name, t = load(role)
    from src.common.calibration import softmax
    from src.task3_sentiment.train import predict_logits
    out = []
    for p in softmax(predict_logits(model, tok, list(texts)), t):
        probs = {l: round(float(v), 4) for l, v in zip(labels, p)}
        label = max(probs, key=probs.get)
        out.append({"label": label, "confidence": probs[label], "probs": probs, "model": name,
                    "temperature": round(t, 4)})
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Classify sentiment with the trained Task 3 models")
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="ind")
    ap.add_argument("--classes", type=int, choices=[2, 3], default=2)
    a = ap.parse_args()
    print(json.dumps(classify(a.text, a.lang, a.classes), ensure_ascii=False, indent=2))
