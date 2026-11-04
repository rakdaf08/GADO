"""MT scoring shared by every Task 2 model (project-spec.md section 5.5).

BLEU and chrF++ come from sacrebleu; the signatures are written to
results/task2_sacrebleu_signature.txt because BLEU numbers are only
comparable under the same signature.
"""

from pathlib import Path

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

from src.common.results import RESULTS, log_results
from src.data.config import PROCESSED

TASK = "task2"
MT_LANGS = ["jav", "sun", "min", "mad", "btk"]
PREDS = RESULTS / "task2_preds"


def load_test(lang: str, split: str = "test") -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "mt" / f"{lang}-{split}.csv")


def score(hyps: list[str], refs: list[str]) -> tuple[dict, dict]:
    bleu, chrf = BLEU(), CHRF(word_order=2)
    metrics = {"bleu": bleu.corpus_score(hyps, [refs]).score,
               "chrf++": chrf.corpus_score(hyps, [refs]).score}
    return metrics, {"bleu": str(bleu.get_signature()), "chrf++": str(chrf.get_signature())}


def evaluate_and_log(exp_id: str, model: str, lang: str, config: str, hyps: list[str], refs: list[str]) -> dict:
    metrics, sigs = score(hyps, refs)
    log_results(TASK, exp_id, model, lang, config, metrics)
    PREDS.mkdir(parents=True, exist_ok=True)
    Path(PREDS / f"{model}-{lang}.txt").write_text("\n".join(h.replace("\n", " ") for h in hyps) + "\n", encoding="utf-8")
    Path(RESULTS / "task2_sacrebleu_signature.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in sigs.items()) + "\n", encoding="utf-8")
    return metrics
