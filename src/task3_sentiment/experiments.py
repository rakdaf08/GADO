import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from src.common.results import RESULTS, log_results
from src.data.config import CORE_LANGS, ROOT
from src.task3_sentiment.datasets import NW_LANGS, NX_LANGS, get, lang_of
from src.task3_sentiment.train import LABELS, Config, evaluate, fine_tune, save

RUNS = RESULTS / "task3_runs"
PREDS = RESULTS / "task3_preds"
MODELS_OUT = ROOT / "models" / "task3"
CKPT = MODELS_OUT / "_ckpt"  # Checkpoint sementara untuk eksperimen few-shot.
ENCODERS = ["indobert", "nusabert"]
FEW_SHOT_N = [50, 100, 250, 500]
FEW_SHOT_SEEDS = [42, 43, 44]
SENSITIVITY_EPOCHS = 20
SENSITIVITY_LRS = [2e-5, 5e-5]
# Bahasa tanpa MT yang model 3 kelasnya perlu diekspor agar demo bisa memberi netral.
EXTRA_LANGS_3CLASS = ["mad", "btk"]


@dataclass
class Run:
    name: str
    model: str
    classes: int
    train: list[str]
    valid: list[str] | None
    evals: list[tuple[str, str, str]]
    phase: int = 1
    cfg: Config = field(default_factory=Config)
    init: str | None = None            # Nama run yang checkpoint-nya menjadi titik awal training.
    few_shot: int | None = None        # Jumlah sampel train dengan proporsi label tetap.
    keep_ckpt: bool = False
    export: bool = False               # Simpan bobot ke models/task3 agar bisa dipakai untuk prediksi.
    save_preds: bool = True

    def cost(self) -> int:
        """Nol kalau datanya belum dibuat, agar --list tetap jalan sebelum data siap."""
        try:
            rows = self.few_shot or sum(len(get(n)) for n in self.train)
        except FileNotFoundError:
            return 0
        return rows * self.cfg.epochs


def plan() -> list[Run]:
    runs = []
    for m in ENCODERS:
        runs.append(Run(f"cind-{m}", m, 2, ["nw-ind-train"], ["nw-ind-valid"], [
            ("nw-ind-test", "C1", "2class-C-ind"), ("nw-ind-test", "C3", "C-ind"),
            ("nw-ind-test", "C4", "C-ind-none"),
            ("nx-ind-test", "C5", "2class-C-ind-nusax-noneutral"),
            ("cm-ind", "C6", "2class-C-ind-noneutral"), ("cm-mix", "C6", "2class-C-ind-noneutral"),
        ], export=True))
        for imb in ("weight", "oversample"):
            runs.append(Run(f"c4-{imb}-{m}", m, 2, ["nw-ind-train"], ["nw-ind-valid"],
                            [("nw-ind-test", "C4", f"C-ind-{imb}")], cfg=Config(imbalance=imb)))
        for lang in NW_LANGS:
            evals = [("nw-%s-test" % lang, "C1", "2class-C-local"), ("nw-%s-test" % lang, "C3", "C-local"),
                     ("nx-%s-test" % lang, "C5", "2class-C-local-nusax-noneutral")]
            evals += [("nw-%s-test" % tgt, "C7", f"src={lang}") for tgt in NW_LANGS]
            if lang in CORE_LANGS:
                evals.append(("nw-%s-test" % lang, "C8", "per-lang"))
            if lang == "jav":
                evals.append(("cm-mix", "C6", "2class-C-local-jav-noneutral"))
            runs.append(Run(f"clocal-{m}-{lang}", m, 2, [f"nw-{lang}-train"], [f"nw-{lang}-valid"], evals,
                            keep_ckpt=(m == "nusabert" and lang in CORE_LANGS)))
        for lang in CORE_LANGS:
            runs.append(Run(f"cmix-{m}-{lang}", m, 2, [f"nw-{lang}-train", "nw-ind-train"], [f"nw-{lang}-valid"],
                            [(f"nw-{lang}-test", "C3", "C-mix")]))
        runs.append(Run(f"multi3-{m}", m, 2, [f"nw-{l}-train" for l in CORE_LANGS],
                        [f"nw-{l}-valid" for l in CORE_LANGS],
                        [(f"nw-{l}-test", "C8", "multi-3") for l in NW_LANGS]))
        for lang in NX_LANGS:
            evals = [(f"nx-{lang}-test", "C2", "3class-nusax")]
            if lang in ("ind", "jav"):
                evals += [("cm-mix", "C6", f"3class-nusax-{lang}"), ("cm-ind", "C6", f"3class-nusax-{lang}")]
            runs.append(Run(f"nx-{m}-{lang}", m, 3, [f"nx-{lang}-train"], [f"nx-{lang}-valid"], evals,
                            export=(lang == "ind")))
    # Model sentimen langsung untuk bahasa yang tidak diterjemahkan.
    runs.append(Run("multi5-nusabert", "nusabert", 2, [f"nw-{l}-train" for l in NW_LANGS],
                    [f"nw-{l}-valid" for l in NW_LANGS],
                    [(f"nw-{l}-test", "C8", "multi-5") for l in NW_LANGS]
                    + [("cm-mix", "C6", "2class-C-local-multi5-noneutral")], export=True))

    # Few-shot dimulai dari checkpoint fase pertama dan dilatih tetap 10 epoch.
    few = Config(epochs=10, batch_size=16)
    for tgt in CORE_LANGS:
        for src in [s for s in CORE_LANGS if s != tgt] + [None]:
            for n in FEW_SHOT_N:
                for seed in FEW_SHOT_SEEDS:
                    cfg = Config(**{**asdict(few), "seed": seed})
                    tag = f"src={src or 'none'}-n={n}-seed={seed}"
                    runs.append(Run(f"c9-{src or 'none'}-{tgt}-n{n}-s{seed}", "nusabert", 2, [f"nw-{tgt}-train"],
                                    None, [(f"nw-{tgt}-test", "C9", tag)], phase=2, cfg=cfg,
                                    init=f"clocal-nusabert-{src}" if src else None, few_shot=n,
                                    save_preds=False))

    # Bandingkan 20 epoch karena NusaBERT belum konvergen pada lima epoch.
    for m in ENCODERS:
        for lang in NX_LANGS:
            for lr in SENSITIVITY_LRS:
                tag = f"3class-nusax-ep{SENSITIVITY_EPOCHS}-lr{lr:g}"
                evals = [(f"nx-{lang}-test", "C2", tag)]
                if lang in ("ind", "jav"):
                    evals += [("cm-mix", "C6", f"{tag}-{lang}"), ("cm-ind", "C6", f"{tag}-{lang}")]
                runs.append(Run(f"nx-{m}-{lang}-ep{SENSITIVITY_EPOCHS}-lr{lr:g}", m, 3, [f"nx-{lang}-train"],
                                [f"nx-{lang}-valid"], evals, phase=3,
                                cfg=Config(epochs=SENSITIVITY_EPOCHS, lr=lr), export=(lang == "ind")))
    # Fase 4: C-ind dilatih lebih lama, dan model 3 kelas mad/btk diekspor agar punya netral.
    runs.append(Run("cind-indobert-ep10", "indobert", 2, ["nw-ind-train"], ["nw-ind-valid"],
                    [("nw-ind-test", "C1", "2class-C-ind-ep10"),
                     ("nx-ind-test", "C5", "2class-C-ind-nusax-noneutral-ep10")],
                    phase=4, cfg=Config(epochs=10), export=True))
    for lang in EXTRA_LANGS_3CLASS:
        runs.append(Run(f"nx-nusabert-{lang}-export", "nusabert", 3, [f"nx-{lang}-train"],
                        [f"nx-{lang}-valid"], [(f"nx-{lang}-test", "C2", "3class-nusax-export")],
                        phase=4, cfg=Config(epochs=SENSITIVITY_EPOCHS, lr=5e-5), export=True))
    # Fase 5: C-ind dilatih pada terjemahan manusia dan keluaran MT sekaligus.
    runs.append(Run("cind-indobert-mtmix", "indobert", 2, ["nw-ind-train", "mt-ind-train"],
                    ["nw-ind-valid"],
                    [("nw-ind-test", "C1", "2class-C-ind-mtmix"),
                     ("nx-ind-test", "C5", "2class-C-ind-nusax-noneutral-mtmix")],
                    phase=5, cfg=Config(epochs=5), export=True))
    return runs


def shard(runs: list[Run], i: int, n: int) -> list[Run]:
    """Membagi run terberat lebih dulu agar beban tiap shard seimbang."""
    loads, owner = [0] * n, {}
    for r in sorted(runs, key=lambda r: (-r.cost(), r.name)):
        k = loads.index(min(loads))
        loads[k] += r.cost()
        owner[r.name] = k
    return [r for r in runs if owner[r.name] == i]


def execute(run: Run, limit: int | None = None) -> None:
    out = RUNS / f"{run.name}.json"
    if out.exists() and not limit:
        print(f"skip {run.name} (done)")
        return
    print(f"run {run.name}", flush=True)
    start = time.perf_counter()
    labels = LABELS[run.classes]
    cut = (lambda d: d.head(limit)) if limit else (lambda d: d)
    train = pd.concat([get(n) for n in run.train], ignore_index=True)
    if run.few_shot:
        from sklearn.model_selection import train_test_split
        train, _ = train_test_split(train, train_size=run.few_shot, stratify=train.label,
                                    random_state=run.cfg.seed)
    valid = cut(pd.concat([get(n) for n in run.valid], ignore_index=True)) if run.valid else None
    init = str(CKPT / run.init) if run.init else run.model
    model, tok, history = fine_tune(init, labels, cut(train), valid, run.cfg)

    rows, scored = [], {}
    for ds, exp, config in run.evals:
        if ds not in scored:
            scored[ds] = evaluate(model, tok, cut(get(ds)), labels, run.cfg.max_len)
            if run.save_preds and not limit:
                (PREDS / run.name).mkdir(parents=True, exist_ok=True)
                scored[ds][1].to_csv(PREDS / run.name / f"{ds}.csv", index=False)
        res = scored[ds][0]
        rows.append({"exp_id": exp, "model": run.model, "lang": lang_of(ds), "config": config,
                     "dataset": ds, "seed": run.cfg.seed, **res})
        print(f"   {exp:<3} {ds:<14} {config:<34} acc {res['accuracy']:.4f}  macroF1 {res['macro_f1']:.4f}")

    info = {"run": {**asdict(run), "cfg": asdict(run.cfg)}, "train_rows": len(train),
            "lowercase": bool(getattr(tok, "do_lower_case", False)), "history": history, "results": rows,
            "seconds": time.perf_counter() - start}
    if run.keep_ckpt:  # Simpan juga saat smoke test agar fase kedua punya checkpoint awal.
        save(model, tok, CKPT / run.name, info)
    if limit:
        print(f"   smoke ok in {info['seconds']:.0f}s (results not written)")
        return
    if run.export:
        save(model, tok, MODELS_OUT / run.name, info, half=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8")
    del model
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def collect() -> int:
    n = 0
    for f in sorted(RUNS.glob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8"))["results"]:
            log_results("task3", r["exp_id"], r["model"], r["lang"], r["config"],
                        {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"]}, seed=r["seed"])
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 3 transformer experiments C1-C9")
    ap.add_argument("--phase", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only", help="regex on run names")
    ap.add_argument("--limit", type=int, help="smoke test: N rows per set, writes nothing")
    ap.add_argument("--model-override", help="replace every encoder, e.g. a tiny model for a smoke test")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()

    if args.collect:
        print(f"logged {collect()} result rows to results/task3_results.csv")
        return
    runs = plan()
    if args.phase:
        runs = [r for r in runs if r.phase == args.phase]
    if args.only:
        runs = [r for r in runs if re.search(args.only, r.name)]
    runs = shard(runs, args.shard, args.num_shards)
    if args.list:
        for r in runs:
            print(f"{r.phase} {r.name:<32} cost {r.cost():>7}  evals {len(r.evals)}")
        print(f"{len(runs)} runs")
        return
    if args.model_override:
        from src.task3_sentiment import train as T
        T.MODELS = {k: args.model_override for k in T.MODELS}
    failed = []
    for r in runs:
        try:
            execute(r, args.limit)
        except Exception as e:  # Lanjutkan run lain; run yang gagal bisa diulang kemudian.
            print(f"{r.name} failed: {type(e).__name__}: {e}", flush=True)
            failed.append(r.name)
    print(f"done; {len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()
