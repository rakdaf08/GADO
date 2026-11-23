"""Menerjemahkan teks daerah NusaWrites ke Indonesia untuk melatih C-ind pada keluaran mesin."""

import argparse
from pathlib import Path

import pandas as pd

from src.data.config import CORE_LANGS, PROCESSED, SPLITS
from src.task3_sentiment.prepare_data import load

OUT = PROCESSED / "sentiment"


def build(model_dir: Path, langs: list[str], splits: list[str], beam: int, batch_size: int) -> None:
    from src.task2_mt.indobart import generate_texts, load_tokenizer
    from transformers import AutoModelForSeq2SeqLM

    tokenizer = load_tokenizer(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True).eval()
    import torch
    if torch.cuda.is_available():
        model.to("cuda")

    for split in splits:
        frames = []
        for lang in langs:
            df = load(lang, split)
            hyp = generate_texts(df.tgt_text.astype(str).tolist(), lang, tokenizer, model,
                                 batch_size=batch_size, beam=beam, max_length=128)
            frames.append(pd.DataFrame({"id": df.id + "-" + lang, "text": hyp, "label": df.label}))
            print(f"{lang}-{split}: {len(hyp)} kalimat diterjemahkan", flush=True)
        out = OUT / f"mt-ind-{split}.csv"
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        print(f"ditulis {out} ({sum(len(f) for f in frames)} baris)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", type=Path, required=True, help=".../best milik IndoBART")
    ap.add_argument("--langs", nargs="+", default=CORE_LANGS, choices=CORE_LANGS)
    ap.add_argument("--splits", nargs="+", default=["train"], choices=SPLITS)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    build(a.model_dir, a.langs, a.splits, a.beam, a.batch_size)


if __name__ == "__main__":
    main()
