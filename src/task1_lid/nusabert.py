"""Fine-tune NusaBERT-base for 12-class sentence LID (project-spec.md section 4.4, A1).

Usage:
    python -m src.task1_lid.nusabert                 # full run, needs a GPU
    python -m src.task1_lid.nusabert --smoke         # 30 rows per class, 1 epoch, CPU is fine

Config from the spec: LazarusNLP/NusaBERT-base, lr 2e-5, batch 32, 4 epochs,
max_len 128. The epoch with the best valid macro-F1 is kept, its softmax
temperature is fitted on valid, then it is scored on test.

Writes models/task1/sentence/nusabert-base/ (HF weights + lid_config.json +
history.json) and {key}_probs.csv for every set in eval_sets.py, so A3, A5,
A6, A8 and A9 can be computed later on a CPU without re-running the model.
Smoke runs go to models/task1/sentence/_smoke/ and are not logged.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

from src.common.results import SEED
from src.common.training import package_versions, seed_everything
from src.task1_lid.eval_sets import eval_sets
from src.task1_lid.sentence import LABELS, MODELS_DIR, NusaBertLID, label_ids, softmax
from src.task1_lid.train import load_splits, log_a1, save_probs

BASE = "LazarusNLP/NusaBERT-base"
NAME = "nusabert-base"


def encode(tok, texts, max_len):
    return [tok(str(t), truncation=True, max_length=max_len) for t in texts]


def batches(features, labels, batch_size, collate, shuffle, gen=None):
    order = torch.randperm(len(features), generator=gen).tolist() if shuffle else range(len(features))
    order = list(order)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        b = collate([features[j] for j in idx])
        if labels is not None:
            b["labels"] = torch.tensor([labels[j] for j in idx])
        yield b


@torch.no_grad()
def logits_of(model, features, collate, device, batch_size=128):
    model.eval()
    out = []
    for b in batches(features, None, batch_size, collate, shuffle=False):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(**{k: v.to(device) for k, v in b.items()}).logits.float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.max_len = 1, 64

    seed_everything(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_splits()
    if args.smoke:
        data = {s: df.groupby("label", group_keys=False).head(30) for s, df in data.items()}
    out = MODELS_DIR / ("_smoke" if args.smoke else NAME)

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    collate = DataCollatorWithPadding(tok)
    feats = {s: encode(tok, df["text"], args.max_len) for s, df in data.items()}
    y_train = label_ids(data["train"]["label"]).tolist()

    steps = args.epochs * ((len(feats["train"]) + args.batch_size - 1) // args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    gen = torch.Generator().manual_seed(SEED)

    history, best_f1 = [], -1.0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for step, b in enumerate(batches(feats["train"], y_train, args.batch_size, collate, True, gen), 1):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = model(**{k: v.to(device) for k, v in b.items()}).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step} loss {total / step:.4f}", flush=True)
        pred = logits_of(model, feats["valid"], collate, device).argmax(1)
        f1 = f1_score(label_ids(data["valid"]["label"]), pred, average="macro")
        history.append({"epoch": epoch, "train_loss": round(total / step, 4), "valid_macro_f1": round(f1, 4),
                        "minutes": round((time.perf_counter() - t0) / 60, 1)})
        print(history[-1], flush=True)
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(out)
            tok.save_pretrained(out)

    lid = NusaBertLID(NAME, out, params={"base": args.base, "lr": args.lr, "batch_size": args.batch_size,
                                         "epochs": args.epochs, "max_len": args.max_len, "warmup": 0.1,
                                         "weight_decay": 0.01, "fp16": device == "cuda"})
    vs = lid.scores(data["valid"]["text"])
    t = lid.calibrate(data["valid"]["text"], data["valid"]["label"])
    pv = softmax(vs, t)
    pt = lid.predict_proba(data["test"]["text"])
    test_pred = [LABELS[i] for i in pt.argmax(1)]
    valid_pred = [LABELS[i] for i in pv.argmax(1)]
    best_epoch = max(history, key=lambda h: h["valid_macro_f1"])["epoch"]
    if args.smoke:
        print(f"[smoke] test acc {accuracy_score(data['test']['label'], test_pred):.3f}, not logged")
    else:
        res = log_a1(NAME, data["test"]["label"], test_pred)
        print(f"{NAME}: test acc {res['accuracy']:.4f} macroF1 {res['macro_f1']:.4f} (best epoch {best_epoch}, T={t:.3f})")
    lid.save(out, train_rows=len(data["train"]), best_epoch=best_epoch, smoke=args.smoke,
             valid_accuracy=round(accuracy_score(data["valid"]["label"], valid_pred), 4),
             valid_macro_f1=round(f1_score(data["valid"]["label"], valid_pred, average="macro"), 4),
             train_minutes=history[-1]["minutes"], versions=package_versions())
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    save_probs(out / "valid_probs.csv", data["valid"], pv)
    save_probs(out / "test_probs.csv", data["test"], pt)

    extra = {k: v for k, v in eval_sets().items() if k not in ("valid", "test")}
    for key, df in extra.items():
        if args.smoke:
            df = df.head(50)
        save_probs(out / f"{key}_probs.csv", df, lid.predict_proba(df["text"]))
        print(f"wrote {key}_probs.csv ({len(df)} rows)")


if __name__ == "__main__":
    main()
