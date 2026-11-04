"""Download every raw dataset into data/raw/ (project-spec.md section 2.3).

Usage: python -m src.data.download [--force]

Files are fetched straight from GitHub / Google Sheets; HuggingFace
`load_dataset` is deliberately not used (the loaders need trust_remote_code).
"""

import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from src.data.config import NUSAWRITES_LANGS, NUSAX_NAMES, RAW, SPLITS

NUSAWRITES = "https://raw.githubusercontent.com/IndoNLP/nusa-writes/main/data"
NUSAX = "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets"
CODEMIX = "https://docs.google.com/spreadsheets/d/1mq2VyPEDfXl7K6p5TbRPsaefYwkuy7RQ/export?format=csv&gid=356398080"
IDENTIFIKASI = "https://github.com/joanitolopo/identifikasi-bahasa/raw/main/DataKlasifikasi.xlsx"


def targets() -> list[tuple[str, str]]:
    """(url, local filename) for every file the project needs."""
    out = []
    for task in ("mt", "senti"):
        for lang in NUSAWRITES_LANGS:
            for s in SPLITS:
                name = f"nusa_kalimat-{task}-{lang}-{s}.csv"
                out.append((f"{NUSAWRITES}/{name}", name))
    for s in SPLITS:
        out.append((f"{NUSAX}/mt/{s}.csv", f"nusax-mt-{s}.csv"))
    for name in NUSAX_NAMES.values():
        for s in SPLITS:
            out.append((f"{NUSAX}/sentiment/{name}/{s}.csv", f"nusax-senti-{name}-{s}.csv"))
        if name != "indonesian":
            out.append((f"{NUSAX}/lexicon/{name}.csv", f"nusax-lexicon-{name}.csv"))
    out.append((CODEMIX, "codemix_jv_id.csv"))
    out.append((IDENTIFIKASI, "identifikasi_bahasa.xlsx"))
    return out


def fetch(url: str, name: str, force: bool) -> str:
    dest = RAW / name
    if dest.exists() and not force:
        return "skip"
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    dest.write_bytes(data)
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    jobs = targets()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch, url, name, args.force): name for url, name in jobs}
    status = {"ok": 0, "skip": 0}
    failed = []
    for fut, name in futures.items():
        try:
            status[fut.result()] += 1
        except Exception as e:
            failed.append((name, e))

    total = sum(p.stat().st_size for p in RAW.iterdir() if p.is_file())
    print(f"{len(jobs)} files: {status['ok']} downloaded, {status['skip']} already present, {len(failed)} failed")
    print(f"data/raw/ total {total / 1e6:.1f} MB")
    for name, e in failed:
        print(f"  FAILED {name}: {e}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
