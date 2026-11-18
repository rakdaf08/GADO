"""Token-level LID data (project-spec.md section 4.3b, experiment A7).

Usage:
    python -m src.task1_lid.build_token_dataset sample      # pick the 150 code-mix sentences
    python -m src.task1_lid.build_token_dataset synthetic   # spliced ind/jav sentences
    python -m src.task1_lid.build_token_dataset review      # correction sheets from prelabel.csv
    python -m src.task1_lid.build_token_dataset compile     # -> codemix_token_annotated.csv

sample: 150 random rows of codemix_jv_id.csv (seed 42), 80 train / 20 valid / 50 test.

synthetic: for each jav parallel pair in data/processed/mt/, cut the Indonesian
and Javanese sentences at the same relative positions and alternate the pieces
(1 or 2 switches; 15% stay pure jav, 10% pure ind). Each split comes from the
matching MT split.

review: data/annotation/prelabel.csv holds automatic first-pass labels. The 150
sentences are dealt to review_{name}.csv, 50 each; the annotator fixes labels
and writes 1 in `dicek` on the first row of each sentence. `cek` marks tokens
that are often wrong (shared words, names, disagreement with the lexicon).

compile: corrected labels, with `source` = who checked the sentence (`prelabel`
if nobody has). Logs the share of labels changed per annotator.
"""

import argparse
import random
import sys

import numpy as np
import pandas as pd

from src.common.results import SEED, log_results
from src.data.config import PROCESSED, ROOT
from src.task1_lid.tokens import TOKEN_LABELS, rule_other, tokenize

ANN = ROOT / "data" / "annotation"
SYN = PROCESSED / "lid_token"
ANNOTATED = PROCESSED / "codemix_token_annotated.csv"
PRELABEL = ANN / "prelabel.csv"
ANNOTATORS = ["kefas", "timur", "raka"]
SHARED_WORDS = {"aku", "apa", "ada", "iya", "ya", "sama", "tapi", "mas", "kok", "lho", "sih", "ga", "gak",
                "g", "mbak", "dek", "cak", "lur", "min", "bro", "di", "tak", "terus", "kuat", "pengen"}


def sample() -> None:
    ANN.mkdir(parents=True, exist_ok=True)
    cm = pd.read_csv(PROCESSED / "codemix_jv_id.csv")
    s = cm.sample(150, random_state=SEED).rename(columns={"jav_text": "text"})
    s = s.assign(split=["train"] * 80 + ["valid"] * 20 + ["test"] * 50)[["id", "split", "text"]]
    s.to_csv(ANN / "sample.csv", index=False)
    print(f"{len(s)} sentences -> data/annotation/sample.csv")


def _splice(ind: list, jav: list, rng: random.Random):
    r = rng.random()
    if r < 0.15 or not ind:
        return jav, ["jav"] * len(jav)
    if r < 0.25 or not jav:
        return ind, ["ind"] * len(ind)
    n_switch = rng.choice([1, 1, 2])
    cuts = sorted(rng.uniform(0.2, 0.8) for _ in range(n_switch))
    bounds = [0.0] + cuts + [1.0]
    side = rng.choice(["ind", "jav"])
    toks, labs = [], []
    for a, b in zip(bounds, bounds[1:]):
        src = ind if side == "ind" else jav
        piece = src[round(a * len(src)):round(b * len(src))]
        toks += piece
        labs += [side] * len(piece)
        side = "jav" if side == "ind" else "ind"
    return toks, labs


def synthetic() -> None:
    SYN.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    for s in ("train", "valid", "test"):
        mt = pd.read_csv(PROCESSED / "mt" / f"jav-{s}.csv")
        rows = []
        for r in mt.itertuples():
            ind, jav = tokenize(r.ind_text), tokenize(r.tgt_text)
            # capitalised on both sides of the pair: a name
            names = {t for t in set(ind) & set(jav) if t[:1].isupper()}
            toks, labs = _splice(ind, jav, rng)
            for k, (t, l) in enumerate(zip(toks, labs)):
                if rule_other(t) or (k > 0 and t in names):
                    l = "other"
                rows.append({"sent_id": f"syn-{r.id}", "tok_idx": k, "token": t, "label": l})
        df = pd.DataFrame(rows)
        df.to_csv(SYN / f"synthetic-{s}.csv", index=False)
        print(f"synthetic-{s}: {df.sent_id.nunique()} sentences, {len(df)} tokens, "
              + ", ".join(f"{l} {v:.1%}" for l, v in df.label.value_counts(normalize=True).items()))


def _read_sheet(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype={"label": str})
    df["label"] = df["label"].str.strip().str.lower()
    return df


def _sheet_problems(name: str, df: pd.DataFrame) -> list[str]:
    bad = df[~df.label.isin(TOKEN_LABELS)]
    if len(bad):
        return [f"{name}: {len(bad)} tokens without a valid label (first at sent {bad.iloc[0].sent_id}, "
                f"token '{bad.iloc[0].token}')"]
    return []


def _flags(pre: pd.DataFrame) -> np.ndarray:
    """Tokens a reviewer should look at twice."""
    from src.task1_lid.tokens import TOKEN_MODELS_DIR, Lexicon
    lex = Lexicon.load(TOKEN_MODELS_DIR / "lexicon-nusax+corpus")
    guess = []
    for _, g in pre.groupby("sent_id", sort=False):
        guess += lex.predict_tokens(list(g.token))
    low = pre.token.str.lower()
    mixed_words = set(pre.assign(w=low).groupby("w").label.nunique().loc[lambda s: s > 1].index)
    rule = pre.token.map(rule_other)
    flag = (low.isin(SHARED_WORDS | mixed_words) | (np.array(guess) != pre.label.values)
            | (pre.token.str[:1].str.isupper() & (pre.tok_idx > 0)) | ((pre.label == "other") & ~rule))
    return (flag & ~rule).values


def review() -> None:
    pre = _read_sheet(PRELABEL)
    split = pd.read_csv(ANN / "sample.csv").set_index("id")["split"]
    rng = np.random.default_rng(SEED)
    ids = np.concatenate([rng.permutation(split[split == s].index.values) for s in ("train", "valid", "test")])
    who = {i: ANNOTATORS[k % len(ANNOTATORS)] for k, i in enumerate(ids)}
    pre["cek"] = np.where(_flags(pre), "?", "")
    pre["dicek"] = ""
    sheet = pre[["sent_id", "tok_idx", "token", "label", "cek", "dicek", "sentence"]]
    for a in ANNOTATORS:
        path = ANN / f"review_{a}.csv"
        if path.exists():
            print(f"skip {path.name}: already exists, delete it first to regenerate")
            continue
        d = sheet[sheet.sent_id.map(who) == a]
        d.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig: Excel on Windows
        print(f"{path.name}: {d.sent_id.nunique()} sentences, {len(d)} tokens, {(d.cek == '?').sum()} marked")


def _reviewed(pre: pd.DataFrame) -> pd.DataFrame:
    """Per token: final label and who checked it (`prelabel` while unchecked)."""
    out = pre[["sent_id", "tok_idx", "token", "label"]].assign(source="prelabel")
    key = ["sent_id", "tok_idx"]
    changed, todo = {}, 0
    for a in ANNOTATORS:
        path = ANN / f"review_{a}.csv"
        if not path.exists():
            print(f"{path.name} missing, run `review` first")
            continue
        d = _read_sheet(path)
        for p in _sheet_problems(path.name, d):
            sys.exit(p)
        m = d.merge(pre, on=key, suffixes=("", "_pre"), validate="one_to_one")
        if len(m) != len(d) or not (m.token == m.token_pre).all():
            sys.exit(f"{path.name}: rows or tokens were edited, only `label` and `dicek` may change")
        done = d.groupby("sent_id", sort=False).dicek.agg(lambda s: any(v.strip() for v in s))
        todo += int((~done).sum())
        m = m[m.sent_id.map(done)]
        idx = out.set_index(key).index.get_indexer(m.set_index(key).index)
        out.loc[idx, "label"] = m.label.values
        out.loc[idx, "source"] = a
        changed[a] = float((m.label != m.label_pre).mean()) if len(m) else 0.0
        print(f"{path.name}: {done.sum()}/{len(done)} sentences checked, {changed[a]:.1%} of their labels changed")
    if todo == 0 and len(changed) == len(ANNOTATORS):
        stats = {f"changed_{a}": v for a, v in changed.items()}
        stats["changed_all"] = float((out.label.values != pre.label.values).mean())
        log_results("task1", "A7", "annotators", "jav-ind", "review-150", stats)
    elif todo:
        print(f"{todo} sentences not checked yet, they keep the first-pass label")
    return out


def compile_() -> None:
    pre = _read_sheet(PRELABEL)
    out = _reviewed(pre)
    split = pd.read_csv(ANN / "sample.csv").set_index("id")["split"]
    out.insert(1, "split", out.sent_id.map(split))
    out.to_csv(ANNOTATED, index=False)
    print(f"{out.sent_id.nunique()} sentences, {len(out)} tokens -> {ANNOTATED.relative_to(ROOT)}")
    print(out.groupby("split").label.value_counts().unstack(fill_value=0).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "synthetic", "review", "compile"])
    {"sample": sample, "synthetic": synthetic, "review": review, "compile": compile_}[ap.parse_args().step]()


if __name__ == "__main__":
    main()
