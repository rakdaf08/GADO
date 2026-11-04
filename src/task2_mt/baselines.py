"""Task 2 CPU baselines (project-spec.md section 5.4, experiment B1).

Usage: python -m src.task2_mt.baselines

    copy-input   output the source sentence unchanged
    lexicon      word-by-word with the NusaX lexicon, longest match first (up to 3 words)

Both run on data/processed/mt/{lang}-test.csv for jav, sun, min, mad, btk.
NLLB zero-shot needs a GPU: see src/task2_mt/nllb_zeroshot.py.
"""

import re

import pandas as pd

from src.data.config import NUSAX_NAMES, RAW
from src.task2_mt.evaluate import MT_LANGS, evaluate_and_log, load_test

_TOKEN = re.compile(r"^(\W*)(.*?)(\W*)$")
MAX_NGRAM = 3


def load_lexicon(lang: str) -> dict[tuple[str, ...], str]:
    name = NUSAX_NAMES[lang]
    df = pd.read_csv(RAW / f"nusax-lexicon-{name}.csv").dropna(subset=["indonesian", name])
    lex = {}
    for local, ind in zip(df[name], df["indonesian"]):
        key = tuple(local.lower().split())
        lex.setdefault(key, ind.lower())  # keep the first sense of ambiguous entries
    return lex


def translate_lexicon(text: str, lex: dict) -> str:
    words = text.split()
    parts = [_TOKEN.match(w).groups() for w in words]  # (leading punct, core, trailing punct)
    out, i = [], 0
    while i < len(words):
        for n in range(min(MAX_NGRAM, len(words) - i), 0, -1):
            key = tuple(p[1].lower() for p in parts[i:i + n])
            if key in lex:
                out.append(parts[i][0] + lex[key] + parts[i + n - 1][2])
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


def main() -> None:
    print(f"{'lang':<6}{'model':<12}{'BLEU':>7}{'chrF++':>8}{'  lexicon coverage'}")
    for lang in MT_LANGS:
        test = load_test(lang)
        src, refs = test["tgt_text"].tolist(), test["ind_text"].tolist()

        m = evaluate_and_log("B1", "copy-input", lang, "test", src, refs)
        print(f"{lang:<6}{'copy-input':<12}{m['bleu']:>7.2f}{m['chrf++']:>8.2f}")

        lex = load_lexicon(lang)
        hyps = [translate_lexicon(s, lex) for s in src]
        changed = sum(h.split() != s.split() for h, s in zip(hyps, src)) / len(src)
        m = evaluate_and_log("B1", "lexicon", lang, "test", hyps, refs)
        print(f"{lang:<6}{'lexicon':<12}{m['bleu']:>7.2f}{m['chrf++']:>8.2f}  {len(lex)} entries, {changed:.0%} sentences changed")


if __name__ == "__main__":
    main()
