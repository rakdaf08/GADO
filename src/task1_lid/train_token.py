"""Token-level LID models, experiment A7 (project-spec.md sections 4.4 and 4.5).

Usage:
    python -m src.task1_lid.train_token --model lexicon
    python -m src.task1_lid.train_token --model crf            # real, synthetic, both
    python -m src.task1_lid.train_token --model nusabert       # needs a GPU
    python -m src.task1_lid.train_token --model nusabert --smoke
    python -m src.task1_lid.train_token --select

Training regimes (A7): real = the 80 train sentences of
data/processed/codemix_token_annotated.csv, synthetic = data/processed/lid_token/,
both = the two together.

Every model is scored on the synthetic valid/test splits and on the real
annotated valid (20) and test (50) sentences: token accuracy, macro-F1 over
jav/ind/other, and switch-point F1. Logged as exp A7 with config
"<regime>|eval=<set>". Token predictions go to models/task1/token/<name>/preds-<set>.csv.

--select picks the lexicon or CRF model with the best switch-point F1 on the real
valid split and writes models/task1/token/best.json for predict.py. NusaBERT is
left out because predict.py runs on CPU.
"""

import argparse
import json
import time

import pandas as pd

from src.common.results import SEED, log_results
from src.task1_lid.build_token_dataset import ANNOTATED, SYN
from src.task1_lid.tokens import TOKEN_LABELS, TOKEN_MODELS_DIR, Lexicon, token_metrics

CRF_PARAMS = {"algorithm": "lbfgs", "c1": 0.1, "c2": 0.1, "max_iterations": 200}


def as_sents(df: pd.DataFrame) -> tuple[list, list, list]:
    ids, toks, labs = [], [], []
    for sid, g in df.sort_values(["sent_id", "tok_idx"]).groupby("sent_id", sort=False):
        ids.append(sid)
        toks.append(g.token.astype(str).tolist())
        labs.append(g.label.tolist())
    return ids, toks, labs


def load_data(smoke: bool = False) -> tuple[dict, dict]:
    """(train sets by regime, eval sets by name); each value is (ids, tokens, labels)."""
    syn = {s: pd.read_csv(SYN / f"synthetic-{s}.csv", keep_default_na=False) for s in ("train", "valid", "test")}
    if smoke:
        syn = {s: d[d.sent_id.isin(d.sent_id.unique()[:60])] for s, d in syn.items()}
    train = {"synthetic": as_sents(syn["train"])}
    evals = {"synthetic-valid": as_sents(syn["valid"]), "synthetic-test": as_sents(syn["test"])}
    if ANNOTATED.exists():
        real = pd.read_csv(ANNOTATED, keep_default_na=False)
        train["real"] = as_sents(real[real.split == "train"])
        train["both"] = tuple(a + b for a, b in zip(train["synthetic"], train["real"]))
        evals["real-valid"] = as_sents(real[real.split == "valid"])
        if (real.split == "test").any():
            evals["real-test"] = as_sents(real[real.split == "test"])
    return train, evals


def model_dir(name: str, smoke: bool):
    out = TOKEN_MODELS_DIR / "_smoke" / name if smoke else TOKEN_MODELS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def report(name: str, model: str, regime: str, predict, evals: dict, smoke: bool) -> dict:
    out = model_dir(name, smoke)
    res_all = {}
    for ev, (ids, toks, gold) in evals.items():
        pred = predict(toks)
        res = token_metrics(gold, pred)
        res_all[ev] = res
        print(f"  {name:<28} {ev:<16} acc {res['accuracy']:.3f}  macroF1 {res['macro_f1']:.3f}  "
              f"switchF1 {res['switch_f1']:.3f}  ({res['tokens']} tok)")
        if smoke:
            continue
        log_results("task1", "A7", model, "jav-ind", f"{regime}|eval={ev}",
                    {k: res[k] for k in ("accuracy", "macro_f1", "switch_f1")})
        rows = [{"sent_id": i, "tok_idx": k, "token": t, "gold": g, "pred": p}
                for i, ts, gs, ps in zip(ids, toks, gold, pred) for k, (t, g, p) in enumerate(zip(ts, gs, ps))]
        pd.DataFrame(rows).to_csv(out / f"preds-{ev}.csv", index=False)
    return res_all


def run_lexicon(train, evals, smoke) -> None:
    for corpus in (False, True):
        lex = Lexicon.build(corpus=corpus)
        out = model_dir(lex.name, smoke)
        lex.save(out)
        print(f"{lex.name}: {len(lex.jav)} jav words, {len(lex.ind)} ind words")
        res = report(lex.name, lex.name, "no-training", lex.predict, evals, smoke)
        _write_scores(out, res)


def word_features(sent: list[str], i: int) -> dict:
    w = sent[i]
    lw = w.lower()
    f = {"bias": 1.0, "w": lw, "len": min(len(w), 10), "is_upper": w.isupper(), "is_title": w.istitle(),
         "is_digit": w.isdigit(), "has_digit": any(c.isdigit() for c in w), "first": i == 0}
    for k in (1, 2, 3, 4):
        f[f"pre{k}"] = lw[:k]
        f[f"suf{k}"] = lw[-k:]
    padded = f"<{lw}>"
    for n in (2, 3):
        for j in range(len(padded) - n + 1):
            f[f"c{n}:{padded[j:j + n]}"] = 1.0
    for off in (-1, 1):
        j = i + off
        if 0 <= j < len(sent):
            f[f"w{off:+d}"] = sent[j].lower()
            f[f"suf3{off:+d}"] = sent[j].lower()[-3:]
        else:
            f[f"w{off:+d}"] = "<s>" if off < 0 else "</s>"
    return f


def run_crf(train, evals, smoke) -> None:
    import sklearn_crfsuite
    feats = lambda sents: [[word_features(s, i) for i in range(len(s))] for s in sents]
    for regime, (_, toks, labs) in train.items():
        t0 = time.perf_counter()
        crf = sklearn_crfsuite.CRF(**CRF_PARAMS)
        crf.fit(feats(toks), labs)
        print(f"crf/{regime}: {len(toks)} sentences, fit {time.perf_counter() - t0:.0f}s")
        name = f"crf-{regime}"
        res = report(name, "crf", regime, lambda s: crf.predict(feats(s)), evals, smoke)
        if not smoke:
            import joblib
            out = model_dir(name, smoke)
            joblib.dump(crf, out / "model.joblib")
            (out / "config.json").write_text(json.dumps({"name": name, "backend": "crf", "regime": regime,
                                                         "params": CRF_PARAMS, "train_sentences": len(toks),
                                                         "seed": SEED}, indent=2) + "\n", encoding="utf-8")
            _write_scores(out, res)


def _write_scores(out, res) -> None:
    (out / "scores.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def run_nusabert(train, evals, smoke, epochs=10, lr=3e-5, batch_size=16, base="LazarusNLP/NusaBERT-base") -> None:
    import torch
    from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                              get_linear_schedule_with_warmup)

    from src.common.training import seed_everything
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if smoke:
        epochs = 1
    tok = AutoTokenizer.from_pretrained(base)
    collate = DataCollatorForTokenClassification(tok)
    lid = {l: i for i, l in enumerate(TOKEN_LABELS)}

    def encode(sents, labs=None):
        feats = []
        for k, s in enumerate(sents):
            enc = tok(s, is_split_into_words=True, truncation=True, max_length=128)
            if labs is not None:
                prev, ys = None, []
                for w in enc.word_ids():
                    ys.append(-100 if w is None or w == prev else lid[labs[k][w]])
                    prev = w
                enc["labels"] = ys
            feats.append(enc)
        return feats

    @torch.no_grad()
    def predict(model, sents):
        model.eval()
        out = []
        for i in range(0, len(sents), 64):
            chunk = sents[i:i + 64]
            enc = tok(chunk, is_split_into_words=True, truncation=True, max_length=128,
                      padding=True, return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).cpu().numpy()
            for b, s in enumerate(chunk):
                labs, seen = ["jav"] * len(s), set()  # words past max_length
                for pos, w in enumerate(enc.word_ids(b)):
                    if w is not None and w not in seen:
                        seen.add(w)
                        labs[w] = TOKEN_LABELS[logits[b, pos]]
                out.append(labs)
        return out

    sel_key = "real-valid" if "real-valid" in evals else "synthetic-valid"
    for regime, (_, toks, labs) in train.items():
        seed_everything(SEED)
        model = AutoModelForTokenClassification.from_pretrained(
            base, num_labels=3, id2label=dict(enumerate(TOKEN_LABELS)), label2id=lid).to(device)
        feats = encode(toks, labs)
        steps = epochs * ((len(feats) + batch_size - 1) // batch_size)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        gen = torch.Generator().manual_seed(SEED)
        name = f"nusabert-token-{regime}"
        out = model_dir(name, smoke)
        scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
        best, history = -1.0, []
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(feats), generator=gen).tolist()
            for i in range(0, len(order), batch_size):
                b = collate([feats[j] for j in order[i:i + batch_size]])
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                    loss = model(**{k: v.to(device) for k, v in b.items()}).loss
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
            ev = evals[sel_key]
            sc = token_metrics(ev[2], predict(model, ev[1]))
            history.append({"epoch": epoch, f"{sel_key}_switch_f1": round(sc["switch_f1"], 4),
                            f"{sel_key}_macro_f1": round(sc["macro_f1"], 4)})
            print(f"{name} {history[-1]}", flush=True)
            # macro-F1 only breaks ties
            score = sc["switch_f1"] + 1e-3 * sc["macro_f1"]
            if score > best:
                best = score
                model.save_pretrained(out)
                tok.save_pretrained(out)
        model = AutoModelForTokenClassification.from_pretrained(out).to(device)
        res = report(name, "nusabert-token", regime, lambda s: predict(model, s), evals, smoke)
        cfg = {"name": name, "backend": "nusabert-token", "regime": regime, "base": base, "lr": lr,
               "batch_size": batch_size, "epochs": epochs, "selected_on": sel_key, "seed": SEED,
               "train_sentences": len(toks), "history": history, "smoke": smoke}
        (out / "lid_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        _write_scores(out, res)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


def select() -> None:
    rows = []
    for d in sorted(p for p in TOKEN_MODELS_DIR.iterdir()
                    if (p / "scores.json").exists() and not p.name.startswith("nusabert")):
        sc = json.loads((d / "scores.json").read_text(encoding="utf-8"))
        if "real-valid" in sc:
            rows.append((sc["real-valid"]["switch_f1"], sc["real-valid"]["macro_f1"], d.name))
    if not rows:
        best = "lexicon-nusax+corpus"
        print("no real-valid scores yet (annotation not compiled), keeping the lexicon")
    else:
        for s, m, name in sorted(rows, reverse=True):
            print(f"  {name:<32} real-valid switchF1 {s:.3f} macroF1 {m:.3f}")
        best = max(rows)[2]
    (TOKEN_MODELS_DIR / "best.json").write_text(json.dumps({"name": best}) + "\n", encoding="utf-8")
    print(f"best.json -> {best}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lexicon", "crf", "nusabert", "all-cpu"])
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="60 synthetic sentences per split, nothing logged")
    args = ap.parse_args()
    if args.model:
        train, evals = load_data(args.smoke)
        print(f"regimes: {list(train)} | eval sets: {list(evals)}")
        runs = {"lexicon": [run_lexicon], "crf": [run_crf], "nusabert": [run_nusabert],
                "all-cpu": [run_lexicon, run_crf]}[args.model]
        for fn in runs:
            fn(train, evals, args.smoke)
    if args.select:
        select()


if __name__ == "__main__":
    main()
