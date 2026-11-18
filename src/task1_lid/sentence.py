"""Sentence-level LID models behind one interface (project-spec.md section 4.4).

Every model returns predict_proba(texts) -> (n, 12) array with columns in
LABELS order, and saves to a directory holding the weights plus config.json.

Backends:
    sklearn    char TF-IDF + LinearSVC / Multinomial NB
    fasttext   fastText supervised
    nusabert   fine-tuned LazarusNLP/NusaBERT-base (GPU, see nusabert.py)

Raw scores are turned into probabilities with a softmax over score / T, where
T is fitted on the valid split (temperature scaling, experiment A8).
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from src.data.config import ROOT

LABELS = ["abs", "bew", "bhp", "btk", "ind", "jav", "mad", "mak", "min", "mui", "rej", "sun"]
MODELS_DIR = ROOT / "models" / "task1" / "sentence"


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(scores: np.ndarray, y: np.ndarray) -> float:
    """T that minimises NLL of softmax(scores / T) on held-out data."""
    from scipy.optimize import minimize_scalar

    def nll(log_t):
        p = softmax(scores, np.exp(log_t))
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-5, 5), method="bounded").x))


def label_ids(labels) -> np.ndarray:
    idx = {l: i for i, l in enumerate(LABELS)}
    return np.array([idx[l] for l in labels])


class LIDModel:
    backend = ""

    def __init__(self, name: str, temperature: float = 1.0, params: dict | None = None):
        self.name, self.temperature, self.params = name, temperature, params or {}

    def scores(self, texts) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, texts) -> np.ndarray:
        return softmax(self.scores(texts), self.temperature)

    def predict(self, texts) -> list[str]:
        return [LABELS[i] for i in self.predict_proba(texts).argmax(1)]

    def calibrate(self, texts, labels) -> float:
        self.temperature = fit_temperature(self.scores(texts), label_ids(labels))
        return self.temperature

    def save(self, out: Path, **extra) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self._save_weights(out)
        cfg = {"name": self.name, "backend": self.backend, "labels": LABELS,
               "temperature": round(self.temperature, 4), "params": self.params, "seed": 42, **extra}
        # HF checkpoints already use config.json
        fname = "lid_config.json" if self.backend == "nusabert" else "config.json"
        (out / fname).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def _save_weights(self, out: Path) -> None:
        raise NotImplementedError


class SklearnLID(LIDModel):
    backend = "sklearn"

    def __init__(self, name, pipe, temperature=1.0, params=None):
        super().__init__(name, temperature, params)
        self.pipe = pipe

    def fit(self, texts, labels, sample_weight=None):
        kw = {}
        if sample_weight is not None:
            kw[f"{self.pipe.steps[-1][0]}__sample_weight"] = sample_weight
        self.pipe.fit(list(texts), list(labels), **kw)
        assert list(self.pipe.classes_) == LABELS
        return self

    def scores(self, texts):
        texts = list(texts)
        if hasattr(self.pipe, "decision_function"):
            return self.pipe.decision_function(texts)
        return self.pipe.predict_log_proba(texts)

    def _save_weights(self, out):
        import joblib
        joblib.dump(self.pipe, out / "model.joblib")


def _ft_line(text: str) -> str:
    return " ".join(str(text).lower().split())


class FastTextLID(LIDModel):
    backend = "fasttext"

    def __init__(self, name="fasttext", model=None, temperature=1.0, params=None):
        super().__init__(name, temperature, params)
        self.model = model

    def fit(self, texts, labels):
        import fasttext
        fd, path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for t, l in zip(texts, labels):
                f.write(f"__label__{l} {_ft_line(t)}\n")
        try:
            self.model = fasttext.train_supervised(path, verbose=0, **self.params)
        finally:
            os.remove(path)
        return self

    def scores(self, texts):
        # model.predict() breaks on numpy 2
        col = {f"__label__{l}": i for i, l in enumerate(LABELS)}
        out = np.full((len(texts), len(LABELS)), 1e-9)
        for r, t in enumerate(texts):
            for p, lab in self.model.f.predict(_ft_line(t) + "\n", len(LABELS), 0.0, "strict"):
                out[r, col[lab]] = max(p, 1e-9)
        return np.log(out)

    def _save_weights(self, out):
        self.model.save_model(str(out / "model.bin"))


class NusaBertLID(LIDModel):
    backend = "nusabert"

    def __init__(self, name, model_dir: Path, temperature=1.0, params=None, batch_size=64):
        super().__init__(name, temperature, params)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.batch_size = batch_size
        id2label = self.model.config.id2label
        self.order = [LABELS.index(id2label[i]) for i in range(len(LABELS))]

    def scores(self, texts):
        texts = [str(t) for t in texts]
        out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i:i + self.batch_size], truncation=True, max_length=128,
                               padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float().cpu().numpy()
                out[i:i + len(logits)][:, self.order] = logits
        return out

    def _save_weights(self, out):
        self.model.save_pretrained(out)
        self.tok.save_pretrained(out)


def load(model_dir: Path) -> LIDModel:
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("backend") == "sklearn":
        import joblib
        return SklearnLID(cfg["name"], joblib.load(model_dir / "model.joblib"), cfg["temperature"], cfg["params"])
    if cfg.get("backend") == "fasttext":
        import fasttext
        return FastTextLID(cfg["name"], fasttext.load_model(str(model_dir / "model.bin")), cfg["temperature"], cfg["params"])
    lid = json.loads((model_dir / "lid_config.json").read_text(encoding="utf-8"))
    return NusaBertLID(lid["name"], model_dir, lid["temperature"], lid["params"])
