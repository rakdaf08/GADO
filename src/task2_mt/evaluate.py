"""MT scoring shared by every Task 2 model (project-spec.md section 5.5).

BLEU and chrF++ come from sacrebleu; the signatures are written to
results/task2_sacrebleu_signature.txt because BLEU numbers are only
comparable under the same signature.
"""

from pathlib import Path
import re

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

from src.common.results import RESULTS, log_results
from src.data.config import PROCESSED

TASK = "task2"
MT_LANGS = ["jav", "sun", "min", "mad", "btk"]
PREDS = RESULTS / "task2_preds"


def load_test(lang: str, split: str = "test") -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "mt" / f"{lang}-{split}.csv")


def score(hyps: list[str], refs: list[str]) -> tuple[dict, dict]:
    if not refs or len(hyps) != len(refs):
        raise ValueError("Expected nonempty, equally sized hypotheses and references")
    bleu, chrf = BLEU(), CHRF(word_order=2)
    metrics = {"bleu": bleu.corpus_score(hyps, [refs]).score,
               "chrf++": chrf.corpus_score(hyps, [refs]).score}
    return metrics, {"bleu": str(bleu.get_signature()), "chrf++": str(chrf.get_signature())}


def evaluate_and_log(exp_id: str, model: str, lang: str, config: str, hyps: list[str], refs: list[str], *, qualified_path: bool = False) -> dict:
    metrics, sigs = score(hyps, refs)
    log_results(TASK, exp_id, model, lang, config, metrics)
    # Include experiment/config in new runs to keep B2/B3/B4 from overwriting B1.
    # Existing baseline scripts retain their historical filenames.
    out = PREDS / re.sub(r"[^A-Za-z0-9_.-]", "_", f"{exp_id}-{model}-{config}") if qualified_path else PREDS
    out.mkdir(parents=True, exist_ok=True)
    Path(out / f"{model}-{lang}.txt").write_text("\n".join(h.replace("\n", " ") for h in hyps) + "\n", encoding="utf-8")
    Path(RESULTS / "task2_sacrebleu_signature.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in sigs.items()) + "\n", encoding="utf-8")
    return metrics


def main(argv=None):
    """Score a locally saved model after training, with predictions per language."""
    import argparse
    import json
    import time
    from src.data.config import CORE_LANGS, NUSAX_NAMES
    from src.task2_mt.prepare_data import read_pairs

    ap = argparse.ArgumentParser(description="Evaluate fine-tuned IndoBART (no training)")
    ap.add_argument("--model-dir", type=Path, required=True, help=".../best, containing run_config.json")
    ap.add_argument("--dataset", choices=["nusawrites", "nusax"], default="nusawrites")
    ap.add_argument("--split", choices=["valid", "test"], default="test")
    ap.add_argument("--langs", nargs="+", choices=CORE_LANGS)
    ap.add_argument("--exp-id", default="B1")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="smoke test only; does not write research results")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--warmup-sentences", type=int, default=0, help="untimed inference warmup before measuring speed")
    args = ap.parse_args(argv)
    if args.beam < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        ap.error("beam, batch-size and limit must be positive")
    if args.warmup_sentences < 0:
        ap.error("warmup-sentences must be nonnegative")
    from src.task2_mt.predict import load_translator
    model, tokenizer, settings = load_translator(args.model_dir, args.device)
    if settings.get("smoke_test"):
        raise ValueError("Smoke-test weights cannot be evaluated as research results")
    if settings.get("data_regime") == "b5-leaky" and args.exp_id != "B5":
        raise ValueError("Leaky experimental weights must be evaluated under exp-id B5")
    langs = args.langs or settings["langs"]
    if set(langs) - set(settings["langs"]):
        raise ValueError("Requested language was not part of this training run")
    model_name = f"indobart-{'multi' if len(settings['langs']) > 1 else settings['langs'][0]}-{args.model_dir.parent.name}"
    config = f"{args.dataset}-{args.split}-beam{args.beam}"
    from src.task2_mt.indobart import generate_texts
    for lang in langs:
        if args.dataset == "nusawrites":
            df = read_pairs(PROCESSED / "mt" / f"{lang}-{args.split}.csv")
        else:
            df = pd.read_csv(PROCESSED / f"nusax-mt-{args.split}.csv", dtype=str, keep_default_na=False)
            df = df.rename(columns={NUSAX_NAMES[lang]: "tgt_text", "indonesian": "ind_text"})
            df = df[df.tgt_text.str.strip().ne("") & df.ind_text.str.strip().ne("")]
        if args.limit:
            df = df.head(args.limit)
        warmup = min(args.warmup_sentences, len(df))
        if warmup:
            generate_texts(df.tgt_text.head(warmup).tolist(), lang, tokenizer, model, args.batch_size,
                           args.beam, settings["max_length"])
        import torch
        device = next(model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        hyps = generate_texts(df.tgt_text.tolist(), lang, tokenizer, model, args.batch_size,
                              args.beam, settings["max_length"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        if args.limit:
            print(json.dumps({"lang": lang, "smoke_only": True, "predictions": hyps}, ensure_ascii=False))
            continue
        result = evaluate_and_log(args.exp_id, model_name, lang, config, hyps, df.ind_text.tolist(), qualified_path=True)
        print(f"{lang}: BLEU {result['bleu']:.2f}; chrF++ {result['chrf++']:.2f}; {elapsed:.1f}s")
        from src.common.training import write_json
        out = PREDS / re.sub(r"[^A-Za-z0-9_.-]", "_", f"{args.exp_id}-{model_name}-{config}")
        details = df[["id", "tgt_text", "ind_text"]].copy()
        details["prediction"] = hyps
        details.to_csv(out / f"{lang}-details.csv", index=False)
        _, sigs = score(hyps, df.ind_text.tolist())
        write_json(out / f"{lang}-evaluation.json", {"model_dir": args.model_dir.resolve(), "beam": args.beam,
                   "dataset": args.dataset, "split": args.split, "count": len(df), "elapsed_seconds": elapsed,
                   "sentences_per_second": len(df) / max(elapsed, 1e-9), "metrics": result,
                   "batch_size": args.batch_size, "warmup_sentences": warmup, "device": str(device),
                   "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                   "dtype": str(next(model.parameters()).dtype), "max_length": settings["max_length"],
                   "signatures": sigs, "training": settings})


if __name__ == "__main__":
    main()
