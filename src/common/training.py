"""Small reusable training helpers; no dependency on a particular NLP task."""

import importlib.metadata
import json
import random
from pathlib import Path

import numpy as np


def seed_everything(seed: int = 42) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def package_versions() -> dict:
    versions = {}
    for name in ("torch", "transformers", "accelerate", "tokenizers", "sentencepiece", "sacrebleu", "pandas"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions
