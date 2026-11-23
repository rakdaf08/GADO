"""Kalibrasi suhu untuk model sentimen, dipasang pada split validasi tiap model."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.common.calibration import brier, ece, fit_temperature, nll, softmax
from src.common.results import log_results
from src.data.config import ROOT
from src.task3_sentiment import datasets
from src.task3_sentiment.predict import CANDIDATES, TEMPERATURES, model_dir, pick

TEMPERATURES = ROOT / "results" / "task3_temperatures.json"
# Suhu di luar rentang ini menandakan masalah lain, bukan sekadar terlalu percaya diri.
T_BOUNDS = (0.2, 20.0)


def load_temperatures() -> dict:
    if not TEMPERATURES.exists():
        return {}
    return json.loads(TEMPERATURES.read_text(encoding="utf-8")).get("models", {})


def temperature_of(name: str) -> float:
    return float(load_temperatures().get(name, {}).get("temperature", 1.0))


def split_frames(names: list[str]) -> list:
    return [datasets.get(n) for n in names]


@lru_cache(maxsize=1)
def _loaded(path: Path):
    """Satu model dimuat sekali lalu dipakai untuk semua split."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return model, tok, labels


def _logits(path: Path, texts: list[str]) -> tuple[np.ndarray, list[str]]:
    from src.task3_sentiment.train import predict_logits
    model, tok, labels = _loaded(path)
    return predict_logits(model, tok, texts), labels


def _gather(names: list[str], labels: list[str]) -> tuple[list[str], np.ndarray]:
    """Menggabungkan beberapa split dan membuang baris berlabel di luar jangkauan model."""
    texts, ys = [], []
    idx = {l: i for i, l in enumerate(labels)}
    for df in split_frames(names):
        keep = df[df.label.isin(labels)]
        texts += keep.text.tolist()
        ys += [idx[l] for l in keep.label]
    return texts, np.array(ys)


def calibrate_model(name: str) -> dict:
    """Memasang suhu pada split validasi model lalu mengukurnya ulang di split test."""
    path = model_dir() / name
    cfg = json.loads((path / "run_config.json").read_text(encoding="utf-8"))["run"]
    valid_names, eval_names = cfg["valid"], sorted({e[0] for e in cfg["evals"]})

    vtexts, vy = _gather(valid_names, _loaded(path)[2])
    vlogits, labels = _logits(path, vtexts)
    fitted = float(np.clip(fit_temperature(vlogits, vy), *T_BOUNDS))
    raw = softmax(vlogits, 1.0)
    ece_raw, ece_fitted = ece(raw, vy)[0], ece(softmax(vlogits, fitted), vy)[0]
    # Suhu dipakai hanya kalau ECE validasi turun; penilaian ini tidak pernah menyentuh split test.
    kept = ece_fitted < ece_raw
    t = fitted if kept else 1.0
    cal = softmax(vlogits, t)
    out = {"temperature": round(t, 4), "fitted_temperature": round(fitted, 4), "applied": kept,
           "labels": labels, "valid": valid_names, "valid_rows": int(len(vy)),
           "valid_ece_raw": round(ece_raw, 4), "valid_ece_calibrated": round(ece(cal, vy)[0], 4),
           "valid_ece_fitted": round(ece_fitted, 4),
           "valid_nll_raw": round(nll(raw, vy), 4), "valid_nll_calibrated": round(nll(cal, vy), 4),
           "test": {}}
    if not kept:
        out["skipped_because"] = "ECE validasi tidak turun, suhu dibiarkan 1.0"

    for ds in eval_names:
        texts, y = _gather([ds], labels)
        if not len(y):
            continue
        lg = _logits(path, texts)[0]
        r, c = softmax(lg, 1.0), softmax(lg, t)
        acc_raw = float((r.argmax(1) == y).mean())
        out["test"][ds] = {"rows": int(len(y)), "accuracy": round(acc_raw, 4),
                           "mean_confidence_raw": round(float(r.max(1).mean()), 4),
                           "mean_confidence_calibrated": round(float(c.max(1).mean()), 4),
                           "ece_raw": round(ece(r, y)[0], 4), "ece_calibrated": round(ece(c, y)[0], 4),
                           "nll_raw": round(nll(r, y), 4), "nll_calibrated": round(nll(c, y), 4),
                           "brier_raw": round(brier(r, y), 4), "brier_calibrated": round(brier(c, y), 4),
                           "accuracy_unchanged": bool((r.argmax(1) == c.argmax(1)).all())}
    return out


def main(names: list[str] | None = None) -> dict:
    names = names or [n for role in CANDIDATES for n in CANDIDATES[role]
                      if (model_dir() / n / "run_config.json").is_file()]
    payload = {"method": "temperature scaling, suhu dipasang pada split validasi tiap model; "
                         "suhu dipakai hanya kalau ECE validasi turun",
               "bounds": list(T_BOUNDS), "seed": 42, "models": {}}
    if TEMPERATURES.is_file():
        payload["models"] = json.loads(TEMPERATURES.read_text(encoding="utf-8")).get("models", {})
    for name in names:
        info = calibrate_model(name)
        payload["models"][name] = info
        status = "" if info["applied"] else f"  [ditolak, suhu pas {info['fitted_temperature']:.3f}]"
        print(f"{name:<32} T {info['temperature']:>7.3f}  valid ECE {info['valid_ece_raw']:.4f} -> "
              f"{info['valid_ece_calibrated']:.4f}  ({info['valid_rows']} baris){status}")
        for ds, m in info["test"].items():
            print(f"  {ds:<16} acc {m['accuracy']:.4f}  ECE {m['ece_raw']:.4f} -> {m['ece_calibrated']:.4f}"
                  f"  conf {m['mean_confidence_raw']:.3f} -> {m['mean_confidence_calibrated']:.3f}")
            log_results("task3", "C10", name, datasets.lang_of(ds), f"calibration|{ds}",
                        {"temperature": info["temperature"], "ece_raw": m["ece_raw"],
                         "ece_calibrated": m["ece_calibrated"], "nll_raw": m["nll_raw"],
                         "nll_calibrated": m["nll_calibrated"], "accuracy": m["accuracy"]})

    payload["roles"] = {role: pick(role).name for role in CANDIDATES
                        if any((model_dir() / n / "run_config.json").is_file() for n in CANDIDATES[role])}
    TEMPERATURES.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {TEMPERATURES.relative_to(ROOT)}")
    return payload


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Fit temperature scaling for the Task 3 sentiment models")
    ap.add_argument("models", nargs="*", help="nama folder model; kosong berarti semua kandidat yang ada")
    main(ap.parse_args().models or None)
