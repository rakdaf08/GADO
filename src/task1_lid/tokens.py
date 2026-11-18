"""Token-level LID helpers (project-spec.md sections 4.3b and 4.4).

One tokenizer for annotation sheets, synthetic data and every token model, so
token indices always line up. Labels are jav / ind / other.

    tokenize(text)          words, numbers, URLs, mentions, hashtags, emoji;
                            plain punctuation is dropped
    rule_other(tok)         tokens that are `other` by rule (docs/annotation_guideline.md)
    token_metrics(g, p)     accuracy, macro-F1 and switch-point F1
    Lexicon                 dictionary baseline (NusaX lexicon + corpus word lists)
"""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.data.config import PROCESSED, RAW, ROOT

TOKEN_LABELS = ["jav", "ind", "other"]
TOKEN_MODELS_DIR = ROOT / "models" / "task1" / "token"

_TOKEN = re.compile(r"https?://\S+|www\.\S+|\[USERNAME\]|@\w+|#\w+|[:;=]['-]?[()DPpOo3/\\|\]\[]+|<3"
                    r"|\w+(?:[-'’]\w+)*|[^\w\s]")
_RULE = re.compile(r"https?://\S+|www\.\S+|\[USERNAME\]|@\w+|#\w+|[:;=]['-]?[()DPpOo3/\\|\]\[]+|<3|\d[\d.,:/-]*")
# applied to 3+ chars only: `kw`, `ak`, `ah` are usually words
_LAUGH = re.compile(r"^(wk|kw|ha|he|hi|xi|ah|ak)+[wkahi]*$", re.I)


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(str(text)):
        if len(t) == 1 and unicodedata.category(t).startswith("P"):
            continue
        out.append(t)
    return out


def rule_other(tok: str) -> bool:
    """Numbers, URLs, mentions, hashtags, emoticons, emoji and laughter are never jav or ind."""
    if _RULE.fullmatch(tok) or (len(tok) >= 3 and _LAUGH.match(tok)):
        return True
    return all(not ch.isalnum() for ch in tok)


def switch_points(labels: list[str]) -> list[bool]:
    """True where a jav/ind token differs from the previous jav/ind token (other is skipped)."""
    out, prev = [], None
    for l in labels:
        if l == "other":
            out.append(False)
            continue
        out.append(prev is not None and l != prev)
        prev = l
    return out


def token_metrics(gold: list[list[str]], pred: list[list[str]]) -> dict:
    g = [l for s in gold for l in s]
    p = [l for s in pred for l in s]
    gs = [x for s in gold for x in switch_points(s)]
    ps = [x for s in pred for x in switch_points(s)]
    return {"accuracy": accuracy_score(g, p),
            "macro_f1": f1_score(g, p, labels=TOKEN_LABELS, average="macro", zero_division=0),
            "switch_f1": f1_score(gs, ps, zero_division=0),
            "tokens": len(g), "gold_switches": sum(gs)}


def _words(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update(w.lower() for w in tokenize(t) if not rule_other(w))
    return c


class Lexicon:
    """Dictionary lookup. A word found in only one list gets that language; a word in
    both (or neither) is ambiguous and takes the majority label of the unambiguous
    words in its sentence, falling back to `default`. Capitalised unknown words that
    are not sentence-initial are treated as names (other)."""

    def __init__(self, jav: set, ind: set, default: str = "jav", name: str = "lexicon"):
        self.jav, self.ind, self.default, self.name = jav, ind, default, name

    @classmethod
    def build(cls, corpus: bool = True, min_count: int = 3, ratio: float = 4.0):
        lex = pd.read_csv(RAW / "nusax-lexicon-javanese.csv")
        single = lambda col: {w.lower() for w in lex[col].dropna().astype(str) if len(w.split()) == 1}
        jav, ind = single("javanese"), single("indonesian")
        name = "lexicon-nusax"
        if corpus:
            train = pd.read_csv(PROCESSED / "lid" / "train.csv")
            cj, ci = _words(train[train.label == "jav"].text), _words(train[train.label == "ind"].text)
            nj, ni = sum(cj.values()), sum(ci.values())
            for w in set(cj) | set(ci):
                fj, fi = cj[w] / nj, ci[w] / ni
                if cj[w] >= min_count and fj >= ratio * fi:
                    jav.add(w)
                elif ci[w] >= min_count and fi >= ratio * fj:
                    ind.add(w)
                elif cj[w] >= min_count and ci[w] >= min_count:
                    jav.add(w)
                    ind.add(w)
            name = "lexicon-nusax+corpus"
        return cls(jav, ind, name=name)

    def _lookup(self, tok: str, first: bool) -> str | None:
        if rule_other(tok):
            return "other"
        w = tok.lower()
        j, i = w in self.jav, w in self.ind
        if j and not i:
            return "jav"
        if i and not j:
            return "ind"
        if not j and not i and tok[:1].isupper() and not first:
            return "other"
        return None

    def predict_tokens(self, tokens: list[str]) -> list[str]:
        labels = [self._lookup(t, k == 0) for k, t in enumerate(tokens)]
        top = Counter(l for l in labels if l in ("jav", "ind")).most_common(2)
        fill = top[0][0] if len(top) == 1 or (len(top) == 2 and top[0][1] > top[1][1]) else self.default
        return [l or fill for l in labels]

    def predict(self, sents: list[list[str]]) -> list[list[str]]:
        return [self.predict_tokens(s) for s in sents]

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "lexicon.json").write_text(json.dumps({"jav": sorted(self.jav), "ind": sorted(self.ind)},
                                                     ensure_ascii=False) + "\n", encoding="utf-8")
        (out / "config.json").write_text(json.dumps({"name": self.name, "backend": "lexicon", "default": self.default,
                                                     "jav_words": len(self.jav), "ind_words": len(self.ind)},
                                                    indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, d: Path):
        words = json.loads((d / "lexicon.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        return cls(set(words["jav"]), set(words["ind"]), cfg["default"], cfg["name"])
