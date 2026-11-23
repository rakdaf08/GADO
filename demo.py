import argparse
import csv
import os
import sys

from src.pipeline.run_pipeline import run, run_direct, supported_langs
from src.task1_lid import predict as lid_mod
from src.task2_mt import predict as mt_mod
from src.task3_sentiment import predict as senti_mod

LANG_NAMES = {"jav": "Javanese", "sun": "Sundanese", "min": "Minangkabau", "ind": "Indonesian",
              "mad": "Madurese", "btk": "Batak", "bew": "Betawi", "mak": "Makassarese",
              "abs": "Ambonese", "bhp": "Bima", "mui": "Musi", "rej": "Rejang"}

CSV_FIELDS = ["text", "lang", "lid_confidence", "translation", "label", "confidence",
              "sentiment_classes", "p_negative", "p_neutral", "p_positive", "sentiment_model",
              "route", "warnings", "elapsed_s"]


def _probs(p: dict) -> str:
    return " | ".join(f"{k} {p[k]:.4f}" for k in ("negative", "neutral", "positive") if k in p)


def _ratio(ratio: dict) -> str:
    """Proporsi bahasa per kata; is_mixed tidak ditampilkan karena deteksinya masih lemah."""
    return "  ".join(f"{k} {v:.0%}" for k, v in ratio.items() if v)


def print_result(r: dict) -> None:
    print(f"\nTeks: {r['text']}")
    if r["lid"]:
        lid = r["lid"]
        print("[1] Language Identification")
        print(f"    Detected : {LANG_NAMES.get(lid['lang'], lid['lang'])} ({lid['lang']})   confidence {lid['confidence']:.2f}")
        print(f"    Top-3    : {' | '.join(f'{l} {p:.2f}' for l, p in lid['top3'])}")
        print(f"    Per kata : {_ratio(lid['mix_ratio'])}")
    if r["mt"]:
        print(f"\n[2] Machine Translation ({r['lang']} -> ind)")
        print(f"    Model    : {r['mt']['model']}")
        print(f"    Output   : {r['mt']['translation']}")
    else:
        print("\n[2] Machine Translation   (skipped)")
    s = r["sentiment"]
    if s is None:
        print("\n[3] Sentiment Analysis   (tidak tersedia untuk bahasa ini)")
        print(f"    Didukung : {', '.join(supported_langs())}")
    else:
        print(f"\n[3] Sentiment Analysis ({len(s['probs'])} kelas)")
        print(f"    Label    : {s['label']}   confidence {s['confidence']:.2f}")
        print(f"    Probs    : {_probs(s['probs'])}")
        print(f"    Model    : {s['model']}")
    for w in r["warnings"]:
        print(f"\nPeringatan: {w}")
    print(f"\nRoute: {r['route']}   Total waktu: {r['elapsed_s']} detik")


def _missing(e: FileNotFoundError) -> str:
    msg = str(e)
    if "MT model" in msg:
        where = os.environ.get("GADO_MT_MODEL_DIR", "models/task2/indobart-multi/best")
        return (f"Bobot MT tidak ditemukan di {where}.\n"
                "    Unduh bobot dari link di README, lalu atur GADO_MT_MODEL_DIR ke folder best.")
    return msg


def run_safe(text: str, classes: int = 3) -> tuple[dict | None, str | None]:
    try:
        return run(text, sentiment_classes=classes), None
    except FileNotFoundError as e:
        return None, _missing(e)
    except (OSError, ValueError, RuntimeError) as e:
        return None, f"Analisis gagal: {e}"


def print_lid_only(text: str, err: str) -> None:
    print(f"Peringatan: {err}\n")
    try:
        lid = lid_mod.predict(text)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"Peringatan: {e}")
        return
    print("[1] Language Identification (MT dan sentimen dilewati)")
    print(f"    Detected : {LANG_NAMES.get(lid['lang'], lid['lang'])} ({lid['lang']})   confidence {lid['confidence']:.2f}")
    print(f"    Top-3    : {' | '.join(f'{l} {p:.2f}' for l, p in lid['top3'])}")
    print(f"    Per kata : {_ratio(lid['mix_ratio'])}")


def show_result(text: str, classes: int, compare: bool = False) -> bool:
    result, error = run_safe(text, classes)
    if error:
        print_lid_only(text, error)
        return False
    print_result(result)
    if compare:
        if result["sentiment"] is None:
            print("\nPerbandingan dilewati: bahasa ini belum punya model sentimen.")
            return True
        try:
            direct = run_direct(text, result["lang"])
        except (OSError, ValueError, RuntimeError) as e:
            print(f"\nPerbandingan gagal: {e}")
            return False
        print("\nPerbandingan (2 kelas)")
        print(f"    Via pipeline : {result['sentiment']['label']} ({result['sentiment']['confidence']:.2f})")
        print(f"    Langsung     : {direct['label']} ({direct['confidence']:.2f})")
    return True


def interactive(classes: int, compare: bool = False) -> None:
    print("GADO - demo pipeline NLP")
    print(f"Sentimen {classes} kelas; bahasa tanpa MT tetap memakai 2 kelas.")
    print("Masukkan kalimat, lalu tekan Enter. Ketik :q untuk selesai.")
    print("Input pertama bisa lebih lama karena model sedang dimuat.")
    while True:
        try:
            text = input("\nTeks> ").strip()
            if text == ":q":
                return
            if text:
                print("Memproses...", flush=True)
                show_result(text, classes, compare)
        except (EOFError, KeyboardInterrupt):
            print()
            return


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="GADO: Guess, trAnslate, Detect Opinion")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--text", help="satu kalimat")
    src.add_argument("--file", help="berkas teks, satu kalimat per baris")
    src.add_argument("--interactive", action="store_true", help="masukkan beberapa kalimat secara bergantian (default)")
    ap.add_argument("--classes", type=int, choices=(2, 3), default=3, help="jumlah kelas sentimen untuk teks Indonesia/hasil MT (default: 3)")
    ap.add_argument("--out", help="CSV keluaran untuk mode --file")
    ap.add_argument("--compare", action="store_true", help="bandingkan pipeline dan klasifikasi langsung; gunakan --classes 2")
    args = ap.parse_args(argv)
    if args.text is not None and not args.text.strip():
        ap.error("--text tidak boleh kosong")
    if args.out and not args.file:
        ap.error("--out hanya tersedia bersama --file")
    if args.compare and args.classes != 2:
        ap.error("--compare memerlukan --classes 2 agar kedua model memakai kelas yang sama")
    if args.compare and args.file:
        ap.error("--compare tersedia pada mode --text atau interaktif")

    stubs = [m.__name__ for m in (lid_mod, mt_mod, senti_mod) if getattr(m, "IS_STUB", False)]
    if stubs:
        print(f"[stub] modul berikut masih stub: {', '.join(stubs)}\n")

    if args.text is not None:
        if not show_result(args.text.strip(), args.classes, args.compare):
            raise SystemExit(2)
        return
    if not args.file:
        interactive(args.classes, args.compare)
        return

    try:
        with open(args.file, encoding="utf-8-sig") as f:
            lines = [line.strip() for line in f if line.strip()]
    except (OSError, UnicodeError) as e:
        ap.error(f"Berkas masukan tidak dapat dibaca: {e}")
    rows = []
    for line in lines:
        r, err = run_safe(line, args.classes)
        if err:
            print(f"Peringatan: {err}")
            sys.exit(2)
        s = r["sentiment"] or {}
        probs = s.get("probs", {})
        rows.append({"text": line, "lang": r["lang"],
                     "lid_confidence": r["lid"]["confidence"] if r["lid"] else "",
                     "translation": r["mt"]["translation"] if r["mt"] else "",
                     "label": s.get("label", ""), "confidence": s.get("confidence", ""),
                     "sentiment_classes": len(probs) if probs else "",
                     "p_negative": probs.get("negative", ""),
                     "p_neutral": probs.get("neutral", ""),
                     "p_positive": probs.get("positive", ""),
                     "sentiment_model": s.get("model", ""),
                     "route": r["route"], "warnings": " | ".join(r["warnings"]), "elapsed_s": r["elapsed_s"]})
    try:
        out = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
        try:
            w = csv.DictWriter(out, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
        finally:
            if args.out:
                out.close()
    except OSError as e:
        ap.error(f"CSV keluaran tidak dapat ditulis: {e}")
    if args.out:
        print(f"{len(rows)} kalimat ditulis ke {args.out}")


if __name__ == "__main__":
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
