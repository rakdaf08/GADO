import json
import os
from functools import lru_cache
from pathlib import Path

from src.data.config import ROOT

IS_STUB = False
SUPPORTED_LANGS = {"jav", "sun", "min"}
DEFAULT_MODEL_DIR = ROOT / "models/task2/indobart-multi/best"


@lru_cache(maxsize=2)
def load_translator(model_dir: Path, device: str = "auto"):
    model_dir = Path(model_dir).resolve()
    config = model_dir / "run_config.json"
    if not config.is_file():
        raise FileNotFoundError(f"No trained MT model in {model_dir}. Train first, or set GADO_MT_MODEL_DIR to the downloaded best directory.")
    settings = json.loads(config.read_text(encoding="utf-8"))
    from src.task2_mt.indobart import load_tokenizer
    import torch
    from transformers import AutoModelForSeq2SeqLM
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tokenizer = load_tokenizer(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True).to(selected).eval()
    return model, tokenizer, settings


def beam_width(settings: dict) -> int:
    """Lebar beam saat inferensi; GADO_MT_BEAM menimpa nilai dari run_config."""
    raw = os.environ.get("GADO_MT_BEAM")
    if raw is None:
        return settings["beam"]
    try:
        beam = int(raw)
    except ValueError:
        raise ValueError(f"GADO_MT_BEAM must be a positive integer, got {raw!r}") from None
    if beam < 1:
        raise ValueError(f"GADO_MT_BEAM must be at least 1, got {beam}")
    return beam


def translate(text: str, src_lang: str) -> dict:
    if src_lang not in SUPPORTED_LANGS:
        raise ValueError(f"src_lang '{src_lang}' not supported by MT, expected one of {sorted(SUPPORTED_LANGS)}")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    model_dir = Path(os.environ.get("GADO_MT_MODEL_DIR", str(DEFAULT_MODEL_DIR))).resolve()
    model, tokenizer, settings = load_translator(model_dir, os.environ.get("GADO_MT_DEVICE", "auto"))
    if settings.get("smoke_test"):
        raise ValueError("Smoke-test weights cannot be used for the real demo")
    if settings.get("data_regime") == "b5-leaky":
        raise ValueError("B5 leaky experimental weights cannot be used for demo/E2E inference")
    if src_lang not in settings["langs"]:
        raise ValueError(f"This model was trained only for {settings['langs']}")
    from src.task2_mt.indobart import generate_texts
    result = generate_texts([text], src_lang, tokenizer, model, batch_size=1,
                            beam=beam_width(settings), max_length=settings["max_length"])[0]
    return {"translation": result, "model": f"indobart-v2-{model_dir.parent.name}"}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Translate using a local fine-tuned MT checkpoint")
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", required=True, choices=sorted(SUPPORTED_LANGS))
    args = ap.parse_args()
    print(json.dumps(translate(args.text, args.lang), ensure_ascii=False, indent=2))
