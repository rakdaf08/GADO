"""Fine-tune IndoBART on the leak-free NusaWrites splits (B1/B2/B3).

Audit/config only: python -m src.task2_mt.train --dry-run
Full training:     python -m src.task2_mt.train --output-dir models/task2/indobart-multi
No test-set scoring happens during model selection. Use evaluate afterwards.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from src.common.training import package_versions, write_json
from src.data.config import CORE_LANGS, ROOT, SEED
from src.task2_mt.prepare_data import load_splits


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--langs", nargs="+", choices=CORE_LANGS, default=CORE_LANGS)
    ap.add_argument("--model", default="indobenchmark/indobart-v2")
    ap.add_argument("--revision", default="main", help="HF model revision; resolved commit is recorded in run_config.json")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "models/task2/indobart-multi")
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--data-regime", choices=["clean", "b5-leaky"], default="clean")
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--learning-rate", type=float, default=5e-5)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--resume-from-checkpoint", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="validate data/config without importing torch or downloading models")
    ap.add_argument("--smoke-test", action="store_true", help="2 optimizer steps on 16 train/4 valid rows per language; no research scores")
    ap.add_argument("--tiny-model", action="store_true", help="random tiny mBART for local wiring test; requires --smoke-test")
    args = ap.parse_args(argv)
    for key in ("batch_size", "eval_batch_size", "grad_accum", "epochs", "learning_rate", "beam", "patience"):
        if getattr(args, key) <= 0:
            ap.error(f"--{key.replace('_', '-')} must be positive")
    if args.max_length < 4 or args.max_length > 1024:
        ap.error("--max-length must be between 4 and 1024")
    if args.tiny_model and not args.smoke_test:
        ap.error("--tiny-model requires --smoke-test")
    if args.smoke_test and args.resume_from_checkpoint:
        ap.error("Do not resume a full run into a smoke test")
    if args.data_regime == "b5-leaky" and not args.output_dir.name.startswith("b5-leaky"):
        ap.error("B5 leaky weights require a separate output-dir named b5-leaky...")
    return args


def check_output_directory(path: Path, resume: bool = False):
    """A preceding smoke subfolder may coexist with the later production run."""
    if path.exists() and not resume:
        existing = [p for p in path.iterdir() if not (p.is_dir() and p.name in {"smoke", "tiny-smoke"})]
        if existing:
            raise FileExistsError(f"{path} already contains run files. Use a new directory or --resume-from-checkpoint.")


def main(argv=None):
    # Flush loss/config lines into Kaggle CLI logs instead of waiting for a full buffer.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)
    if args.data_regime == "b5-leaky":
        from src.task2_mt.ablation_data import load_ablation_splits
        frames, data_report = load_ablation_splits(args.langs, train_fraction=args.train_fraction)
    else:
        frames, data_report = load_splits(args.langs, train_fraction=args.train_fraction)
    if args.smoke_test:
        frames["train"] = frames["train"].groupby("lang", sort=False).head(16).reset_index(drop=True)
        frames["valid"] = frames["valid"].groupby("lang", sort=False).head(4).reset_index(drop=True)
        args.output_dir = args.output_dir / ("tiny-smoke" if args.tiny_model else "smoke")
    settings = dict(vars(args))
    settings.update(seed=SEED, versions=package_versions(), source_column="tgt_text", target_column="ind_text",
                    rows={s: f.groupby("lang").size().to_dict() for s, f in frames.items()},
                    data=data_report, smoke_test=args.smoke_test)
    for split, counts in settings["rows"].items():
        print(f"{split}: {counts}")
    print(f"Output: {args.output_dir}\nModel selection: macro chrF++ across validation languages only")
    if args.dry_run:
        print("PASS: data and arguments checked; no model downloaded or training started")
        return
    check_output_directory(args.output_dir, resume=bool(args.resume_from_checkpoint))
    if args.resume_from_checkpoint and not (args.resume_from_checkpoint / "trainer_state.json").is_file():
        raise FileNotFoundError("--resume-from-checkpoint must point to a Trainer checkpoint directory")
    if args.resume_from_checkpoint:
        previous_path = args.output_dir / "run_config.json"
        if not previous_path.is_file() or args.resume_from_checkpoint.resolve().parent != args.output_dir.resolve():
            raise ValueError("Resume must use a checkpoint inside the original output-dir with its run_config.json")
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        if previous.get("data_regime", "clean") != args.data_regime:
            raise ValueError("Resume data regime mismatch")
        for key in ("langs", "model", "revision", "train_fraction", "batch_size", "grad_accum", "max_length", "seed",
                    "epochs", "learning_rate", "beam", "precision", "gradient_checkpointing"):
            if previous[key] != settings[key]:
                raise ValueError(f"Resume config mismatch: {key}. Use the original run arguments.")
        if [f["sha256"] for f in previous["data"]["files"]] != [f["sha256"] for f in data_report["files"]]:
            raise ValueError("Dataset files changed since the original run")
        if previous["data"]["holdout_sha256"] != data_report["holdout_sha256"]:
            raise ValueError("Holdout changed since the original run")

    os.environ.setdefault("USE_TF", "0")
    from src.common.training import seed_everything
    from src.task2_mt.indobart import (MTCollator, PairDataset, configure_model, decode_ids, load_tokenizer)
    from src.task2_mt.evaluate import score
    import numpy as np
    import torch
    from transformers import (AutoModelForSeq2SeqLM, EarlyStoppingCallback, MBartConfig,
                              MBartForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments)

    seed_everything(SEED)
    # Tiny CPU tests should not spawn a thread per core on small matrix products.
    if args.tiny_model:
        torch.set_num_threads(2)
    precision = ("fp16" if torch.cuda.is_available() else "fp32") if args.precision == "auto" else args.precision
    if precision != "fp32" and not torch.cuda.is_available():
        raise ValueError("fp16/bf16 training requires a CUDA GPU; use --precision fp32 on CPU")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bf16; use fp16 or fp32")
    settings["resolved_precision"] = precision
    settings["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    local_model = Path(args.model).is_dir()
    revision = (previous.get("resolved_model_revision") or args.revision) if args.resume_from_checkpoint else args.revision
    model_kwargs = {} if local_model else {"revision": revision}
    tokenizer = load_tokenizer(args.model, **model_kwargs)
    if args.tiny_model:
        model = MBartForConditionalGeneration(MBartConfig(
            vocab_size=len(tokenizer), d_model=32, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=128,
            bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id))
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, **model_kwargs)
    settings["resolved_model_revision"] = getattr(model.config, "_commit_hash", None)
    configure_model(model, tokenizer, args.beam, args.max_length)
    if args.gradient_checkpointing:
        model.config.use_cache = False
    train_data = PairDataset(frames["train"], tokenizer, args.max_length)
    valid_data = PairDataset(frames["valid"], tokenizer, args.max_length)

    def metrics(prediction):
        predictions = prediction.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        hyps = decode_ids(tokenizer, predictions)
        scores = {}
        for lang in args.langs:
            mask = frames["valid"].lang.eq(lang).to_numpy()
            values, _ = score([h for h, keep in zip(hyps, mask) if keep], frames["valid"].loc[mask, "target"].tolist())
            scores[f"bleu_{lang}"] = values["bleu"]
            scores[f"chrf_{lang}"] = values["chrf++"]
        scores["bleu"] = float(np.mean([scores[f"bleu_{l}"] for l in args.langs]))
        scores["chrf"] = float(np.mean([scores[f"chrf_{l}"] for l in args.langs]))
        return scores

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir), num_train_epochs=args.epochs,
        learning_rate=args.learning_rate, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size, gradient_accumulation_steps=args.grad_accum,
        eval_strategy="steps" if args.smoke_test else "epoch",
        save_strategy="steps" if args.smoke_test else "epoch",
        eval_steps=1 if args.smoke_test else None, save_steps=1 if args.smoke_test else 500,
        max_steps=2 if args.smoke_test else -1,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="chrf", greater_is_better=True,
        predict_with_generate=True, generation_num_beams=args.beam, generation_max_length=args.max_length,
        fp16=precision == "fp16", bf16=precision == "bf16", seed=SEED, data_seed=SEED,
        gradient_checkpointing=args.gradient_checkpointing, logging_steps=1 if args.smoke_test else 50,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        eval_accumulation_steps=1, dataloader_num_workers=0, report_to="none", save_safetensors=True,
        dataloader_pin_memory=torch.cuda.is_available(), disable_tqdm=True,
    )
    write_json(args.output_dir / "run_config.json", settings)
    trainer = Seq2SeqTrainer(model=model, args=training_args, processing_class=tokenizer,
                            data_collator=MTCollator(tokenizer), train_dataset=train_data, eval_dataset=valid_data,
                            compute_metrics=metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)])
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    # Final directory is the validation-selected model; checkpoint-* also keep optimizer/RNG for resume.
    best = args.output_dir / "best"
    model.config.use_cache = True
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    write_json(best / "run_config.json", settings)
    trainer.save_state()
    write_json(args.output_dir / "training_history.json", trainer.state.log_history)
    write_json(args.output_dir / "selection.json", {"best_metric": trainer.state.best_metric,
               "best_checkpoint": trainer.state.best_model_checkpoint, "metric": "validation macro chrF++"})
    print(f"Saved validation-selected model: {best}")
    if args.smoke_test:
        print("SMOKE ONLY: these weights/scores are not research results. Test set was not scored.")


if __name__ == "__main__":
    main()
