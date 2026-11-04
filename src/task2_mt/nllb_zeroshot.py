"""NLLB-200-distilled-600M zero-shot baseline (project-spec.md section 5.4, experiment B1).

Usage (GPU, e.g. Kaggle):  python -m src.task2_mt.nllb_zeroshot
Smoke test on CPU:         python -m src.task2_mt.nllb_zeroshot --limit 4 --langs jav

NLLB has no Madurese or Toba Batak, so only jav, sun, min are translated.
Scores go to results/task2_results.csv and outputs to results/task2_preds/.
"""

import argparse
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.task2_mt.evaluate import evaluate_and_log, load_test

MODEL = "facebook/nllb-200-distilled-600M"
NLLB_CODES = {"jav": "jav_Latn", "sun": "sun_Latn", "min": "min_Latn"}
TGT = "ind_Latn"


def translate(texts: list[str], lang: str, tok, model, device: str, beam: int, batch_size: int) -> list[str]:
    tok.src_lang = NLLB_CODES[lang]
    bos = tok.convert_tokens_to_ids(TGT)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch, less padding
    out = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=beam, max_new_tokens=256)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = t
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=list(NLLB_CODES), choices=list(NLLB_CODES))
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, help="only the first N test sentences (smoke test, not logged)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"device {device}, loading {MODEL}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(device=device, dtype=dtype).eval()

    for lang in args.langs:
        test = load_test(lang)
        if args.limit:
            test = test.head(args.limit)
        t0 = time.perf_counter()
        hyps = translate(test["tgt_text"].tolist(), lang, tok, model, device, args.beam, args.batch_size)
        secs = time.perf_counter() - t0
        if args.limit:
            for s, h, r in zip(test["tgt_text"], hyps, test["ind_text"]):
                print(f"SRC {s}\nHYP {h}\nREF {r}\n")
            continue
        m = evaluate_and_log("B1", "nllb-600m-zeroshot", lang, f"test-beam{args.beam}", hyps, test["ind_text"].tolist())
        print(f"{lang}: BLEU {m['bleu']:.2f}  chrF++ {m['chrf++']:.2f}  ({secs:.0f}s, {len(test) / secs:.1f} sent/s)")


if __name__ == "__main__":
    main()
