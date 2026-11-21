import html
import re

import pandas as pd

from src.data.config import PROCESSED, RAW, SPLITS

LEVELS = ("raw", "encoding", "full")

# Pola teks UTF-8 yang salah dibaca sebagai cp1252 atau latin-1.
_MOJIBAKE_RUN = re.compile("[\u0080-ÿŒœŠšŸŽžƒ"
                           "ˆ˜–—‘-„†-•…‰"
                           "‹›€™]{2,}")
_REPLACEMENT = "�"
_REDUP = re.compile(r"(\w+)²")  # opo² -> opo-opo
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿️‍]")
_SPACES = re.compile(r"\s+")


def _to_bytes(run: str) -> bytes:
    out = bytearray()
    for ch in run:
        try:
            out += ch.encode("cp1252")
        except UnicodeEncodeError:
            out.append(ord(ch))  # Pertahankan byte yang tidak punya padanan di cp1252.
    return bytes(out)


def _fix_run(m: re.Match) -> str:
    run = m.group(0)
    try:
        return _to_bytes(run).decode("utf-8")
    except (UnicodeDecodeError, ValueError):
        return run


def fix_encoding(text: str) -> str:
    text = _MOJIBAKE_RUN.sub(_fix_run, text)
    # Karakter rusak di tengah kata biasanya apostrof, misalnya de'e.
    text = re.sub(rf"(?<=\w){_REPLACEMENT}(?=\w)", "'", text)
    text = text.replace(_REPLACEMENT, " ")
    text = html.unescape(text).replace("­", "")
    return _REDUP.sub(r"\1-\1", text)


def clean_text(text: str, level: str = "full") -> str:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    if level == "raw" or not isinstance(text, str):
        return text
    text = fix_encoding(text)
    if level == "full":
        text = _EMOJI.sub(" ", _URL.sub(" ", text))
    return _SPACES.sub(" ", text).strip()


def _codemix(report: list) -> None:
    df = pd.read_csv(RAW / "codemix_jv_id.csv")
    df.columns = ["jav_text_raw", "label", "ind_text_raw"]
    n = len(df)
    df.insert(0, "id", [f"codemix-{i}" for i in range(n)])
    df["label"] = df["label"].map({-1: "negative", 0: "neutral", 1: "positive"})
    df["jav_text"] = df["jav_text_raw"].map(clean_text)
    df["ind_text"] = df["ind_text_raw"].map(clean_text)
    changed = int((df["jav_text"] != df["jav_text_raw"].str.strip()).sum())
    df = df[df["jav_text"].str.len() > 0]
    df[["id", "jav_text", "ind_text", "label", "jav_text_raw", "ind_text_raw"]].to_csv(
        PROCESSED / "codemix_jv_id.csv", index=False)
    report.append(("code_mixed_jv_id", n, len(df), f"{changed} jav texts changed by cleaning"))


def _identifikasi(report: list) -> None:
    df = pd.read_excel(RAW / "identifikasi_bahasa.xlsx")
    n = len(df)
    # Ambon dipetakan ke kode abs milik NusaWrites.
    df["label"] = df["label"].map({"Jawa": "jav", "Indo": "ind", "Ambon": "abs"})
    df["text"] = df["cleanText"].map(clean_text)
    df = df[df["text"].fillna("").str.len() > 0]
    empty = n - len(df)
    dupes = int(df.duplicated(["text", "label"]).sum())
    df = df.drop_duplicates(["text", "label"])
    df.insert(0, "id", [f"idb-{i}" for i in range(len(df))])
    df[["id", "text", "label"]].to_csv(PROCESSED / "identifikasi_bahasa.csv", index=False)
    report.append(("identifikasi_bahasa", n, len(df), f"{empty} empty, {dupes} exact duplicates dropped"))


def _nusax_mt(report: list) -> None:
    for s in SPLITS:
        df = pd.read_csv(RAW / f"nusax-mt-{s}.csv").drop(columns="Unnamed: 0")
        errors = int((df == "#ERROR!").sum().sum())
        # Kosongkan sel yang rusak; kolom lain pada baris ini masih bisa dipakai.
        df = df.mask(df == "#ERROR!")
        df.insert(0, "id", range(len(df)))
        df.to_csv(PROCESSED / f"nusax-mt-{s}.csv", index=False)
        report.append((f"nusax-mt-{s}", len(df), len(df), f"{errors} '#ERROR!' cells set to empty"))


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    report = []
    _codemix(report)
    _identifikasi(report)
    _nusax_mt(report)
    rep = pd.DataFrame(report, columns=["dataset", "rows_in", "rows_out", "note"])
    rep["dropped"] = rep["rows_in"] - rep["rows_out"]
    rep = rep[["dataset", "rows_in", "rows_out", "dropped", "note"]]
    rep.to_csv(PROCESSED / "clean_report.csv", index=False)
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
