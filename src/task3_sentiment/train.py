"""Melatih model klasifikasi sentimen."""

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

MODELS = {
    "indobert": "indobenchmark/indobert-base-p1",
    "nusabert": "LazarusNLP/NusaBERT-base",
}
LABELS = {2: ["negative", "positive"], 3: ["negative", "neutral", "positive"]}


@dataclass
class Config:
    lr: float = 2e-5
    batch_size: int = 32
    epochs: int = 5
    max_len: int = 128
    warmup: float = 0.1
    weight_decay: float = 0.01
    imbalance: str = "none"
    seed: int = 42
    extra: dict = field(default_factory=dict)


def metrics(y_true, y_pred, labels) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)}


def oversample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    top = df.label.value_counts().max()
    parts = [g.sample(top, replace=len(g) < top, random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(name_or_path: str, labels: list[str]):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = MODELS.get(name_or_path, name_or_path)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={l: i for i, l in enumerate(labels)}, ignore_mismatched_sizes=True)
    return model.float(), tok


def predict_logits(model, tok, texts: list[str], max_len: int = 128, batch_size: int = 64) -> np.ndarray:
    """Logit mentah, dipakai kalibrasi suhu; urutan mengikuti masukan."""
    import torch
    device = next(model.parameters()).device
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(device)
            out[idx] = model(**enc).logits.float().cpu().numpy()
    return out


def predict_proba(model, tok, texts: list[str], max_len: int = 128, batch_size: int = 64) -> np.ndarray:
    """Batch diurutkan menurut panjang teks; probabilitas dikembalikan sesuai urutan masukan."""
    import torch
    device = next(model.parameters()).device
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**enc).logits
            out[idx] = torch.softmax(logits.float(), -1).cpu().numpy()
    return out


def evaluate(model, tok, df: pd.DataFrame, labels: list[str], max_len: int = 128) -> tuple[dict, pd.DataFrame]:
    """Evaluasi hanya pada baris dengan label yang didukung model."""
    df = df[df.label.isin(labels)].reset_index(drop=True)
    probs = predict_proba(model, tok, df.text.tolist(), max_len)
    pred = [labels[i] for i in probs.argmax(1)]
    preds = df[["id", "label"]].assign(pred=pred, **{f"p_{l}": probs[:, i].round(4) for i, l in enumerate(labels)})
    return metrics(df.label, pred, labels), preds


def fine_tune(init: str, labels: list[str], train: pd.DataFrame, valid: pd.DataFrame | None, cfg: Config):
    """Mengembalikan (model, tokenizer, history); init berupa nama model atau folder checkpoint."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    from src.common.training import seed_everything
    seed_everything(cfg.seed)
    device = _device()
    model, tok = load(init, labels)
    model.to(device)

    train = train[train.label.isin(labels)].reset_index(drop=True)
    if cfg.imbalance == "oversample":
        train = oversample(train, cfg.seed)
    y = torch.tensor(train.label.map({l: i for i, l in enumerate(labels)}).values)
    weight = None
    if cfg.imbalance == "weight":
        counts = torch.bincount(y, minlength=len(labels)).float()
        weight = (len(y) / (len(labels) * counts.clamp(min=1))).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    steps_per_epoch = math.ceil(len(train) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup * total), total)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(cfg.seed)
    texts = train.text.tolist()

    history, best, best_state = [], -1.0, None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        start, running = time.perf_counter(), 0.0
        for b in torch.randperm(len(train), generator=gen).split(cfg.batch_size):
            enc = tok([texts[i] for i in b.tolist()], truncation=True, max_length=cfg.max_len,
                      padding=True, return_tensors="pt").to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), y[b].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * len(b)
        row = {"epoch": epoch, "train_loss": running / len(train), "seconds": time.perf_counter() - start}
        if valid is not None:
            row.update({f"valid_{k}": v for k, v in evaluate(model, tok, valid, labels, cfg.max_len)[0].items()})
            if row["valid_macro_f1"] > best:
                best = row["valid_macro_f1"]
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        history.append(row)
        print("   ", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, tok, history


def save(model, tok, out: Path, info: dict, half: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (model.half() if half else model).save_pretrained(out)
    model.float()
    tok.save_pretrained(out)
    (out / "run_config.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str) + "\n",
                                         encoding="utf-8")


def main() -> None:
    import argparse

    from src.task3_sentiment.datasets import get

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="indobert", help=f"{list(MODELS)} or a checkpoint dir")
    ap.add_argument("--classes", type=int, choices=[2, 3], default=2)
    ap.add_argument("--train", nargs="+", required=True, help="dataset names, see datasets.py")
    ap.add_argument("--valid", nargs="*", default=[])
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--imbalance", choices=["none", "weight", "oversample"], default="none")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--limit", type=int, help="smoke test: use only the first N train/valid/test rows")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    labels = LABELS[args.classes]
    cut = (lambda d: d.head(args.limit)) if args.limit else (lambda d: d)
    train = cut(pd.concat([get(n) for n in args.train], ignore_index=True))
    valid = cut(pd.concat([get(n) for n in args.valid], ignore_index=True)) if args.valid else None
    cfg = Config(epochs=args.epochs, imbalance=args.imbalance)
    model, tok, history = fine_tune(args.model, labels, train, valid, cfg)
    scores = {n: evaluate(model, tok, cut(get(n)), labels)[0] for n in args.test}
    print(json.dumps(scores, indent=2))
    if args.out:
        save(model, tok, args.out, {"init": args.model, "labels": labels, "train": args.train,
                                    "config": asdict(cfg), "history": history, "test": scores})


if __name__ == "__main__":
    main()
