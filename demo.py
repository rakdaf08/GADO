"""GADO command-line demo. Owner: Orang A (13523113).

Modes (project-spec.md section 8):
    python demo.py --text "tapi ujunge ngilang yo podo wae min"
    python demo.py --file contoh.txt --out hasil.csv
    python demo.py --text "..." --compare

Without the MT weights only the LID result is shown (exit code 2).
"""

import argparse
import csv
import os
import sys

from src.pipeline.run_pipeline import run, run_direct
from src.task1_lid import predict as lid_mod
from src.task2_mt import predict as mt_mod
from src.task3_sentiment import predict as senti_mod

LANG_NAMES = {"jav": "Javanese", "sun": "Sundanese", "min": "Minangkabau", "ind": "Indonesian",
              "mad": "Madurese", "btk": "Batak", "bew": "Betawi", "mak": "Makassarese",
              "abs": "Ambonese", "bhp": "Bima", "mui": "Musi", "rej": "Rejang"}


def _probs(p: dict) -> str:
    return " | ".join(f"{k} {v:.2f}" for k, v in p.items())


def print_result(r: dict) -> None:
    if r["lid"]:
        lid = r["lid"]
        print("[1] Language Identification")
        print(f"    Detected : {LANG_NAMES.get(lid['lang'], lid['lang'])} ({lid['lang']})   confidence {lid['confidence']:.2f}")
        print(f"    Top-3    : {' | '.join(f'{l} {p:.2f}' for l, p in lid['top3'])}")
        print(f"    Mixed    : {lid['is_mixed']}   {lid['mix_ratio']}")
    if r["mt"]:
        print(f"\n[2] Machine Translation ({r['lang']} -> ind)")
        print(f"    Model    : {r['mt']['model']}")
        print(f"    Output   : {r['mt']['translation']}")
    else:
        print("\n[2] Machine Translation   (skipped)")
    s = r["sentiment"]
    print("\n[3] Sentiment Analysis")
    print(f"    Label    : {s['label']}   confidence {s['confidence']:.2f}")
    print(f"    Probs    : {_probs(s['probs'])}")
    for w in r["warnings"]:
        print(f"\n[!] {w}")
    print(f"\nRoute: {r['route']}   Total waktu: {r['elapsed_s']} detik")


def _missing(e: FileNotFoundError) -> str:
    msg = str(e)
    if "MT model" in msg:
        where = os.environ.get("GADO_MT_MODEL_DIR", "models/task2/indobart-multi/best")
        return (f"Bobot MT tidak ditemukan di {where}.\n"
                "    Bobot tidak di-commit. Minta link bobotnya ke Timur, ekstrak, lalu set\n"
                "    GADO_MT_MODEL_DIR=<folder .../best> sebelum menjalankan demo.")
    return msg


def run_safe(text: str) -> tuple[dict | None, str | None]:
    try:
        return run(text), None
    except FileNotFoundError as e:
        return None, _missing(e)


def print_lid_only(text: str, err: str) -> None:
    print(f"[!] {err}\n")
    try:
        lid = lid_mod.predict(text)
    except FileNotFoundError as e:
        print(f"[!] {e}")
        return
    print("[1] Language Identification (MT dan sentimen dilewati)")
    print(f"    Detected : {LANG_NAMES.get(lid['lang'], lid['lang'])} ({lid['lang']})   confidence {lid['confidence']:.2f}")
    print(f"    Top-3    : {' | '.join(f'{l} {p:.2f}' for l, p in lid['top3'])}")
    print(f"    Mixed    : {lid['is_mixed']}   {lid['mix_ratio']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="GADO: Guess, trAnslate, Detect Opinion")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="satu kalimat")
    src.add_argument("--file", help="berkas teks, satu kalimat per baris")
    ap.add_argument("--out", help="CSV keluaran untuk mode --file")
    ap.add_argument("--compare", action="store_true", help="bandingkan via terjemahan vs klasifikasi langsung")
    args = ap.parse_args()

    stubs = [m.__name__ for m in (lid_mod, mt_mod, senti_mod) if getattr(m, "IS_STUB", False)]
    if stubs:
        print(f"[stub] modul berikut masih stub: {', '.join(stubs)}\n")

    if args.text:
        r, err = run_safe(args.text)
        if err:
            print_lid_only(args.text, err)
            sys.exit(2)
        print_result(r)
        if args.compare:
            d = run_direct(args.text, r["lang"])
            print("\n--- Compare ---")
            print(f"    Via terjemahan : {r['sentiment']['label']} ({r['sentiment']['confidence']:.2f})")
            print(f"    Langsung       : {d['label']} ({d['confidence']:.2f})")
        return

    with open(args.file, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    rows = []
    for line in lines:
        r, err = run_safe(line)
        if err:
            print(f"[!] {err}")
            sys.exit(2)
        rows.append({"text": line, "lang": r["lang"],
                     "lid_confidence": r["lid"]["confidence"] if r["lid"] else "",
                     "translation": r["mt"]["translation"] if r["mt"] else "",
                     "label": r["sentiment"]["label"], "confidence": r["sentiment"]["confidence"],
                     "route": r["route"], "elapsed_s": r["elapsed_s"]})
    out = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
    w = csv.DictWriter(out, fieldnames=list(rows[0]) if rows else ["text"])
    w.writeheader()
    w.writerows(rows)
    if args.out:
        out.close()
        print(f"{len(rows)} kalimat ditulis ke {args.out}")


if __name__ == "__main__":
    main()
