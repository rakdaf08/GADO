"""Recompute and summarize all B4/B6 scores from saved predictions."""

import json
import math
from pathlib import Path

import pandas as pd

from src.common.results import RESULTS
from src.common.training import write_json
from src.data.config import CORE_LANGS, NUSAX_NAMES, PROCESSED
from src.task2_mt.evaluate import score


def main():
    log = pd.read_csv(RESULTS / "task2_results.csv")
    rows = []
    for exp, dataset, beams, count in (("B4", "nusawrites", (1, 4, 5, 8), 2000), ("B6", "nusax", (5,), 400)):
        for beam in beams:
            config = f"{dataset}-test-beam{beam}"
            folder = RESULTS / "task2_preds" / f"{exp}-indobart-multi-indobart-multi-{config}"
            for lang in CORE_LANGS:
                detail = pd.read_csv(folder / f"{lang}-details.csv", dtype=str, keep_default_na=False)
                meta = json.loads((folder / f"{lang}-evaluation.json").read_text(encoding="utf-8"))
                if dataset == "nusawrites":
                    expected = pd.read_csv(PROCESSED / "mt" / f"{lang}-test.csv", dtype=str, keep_default_na=False)
                else:
                    expected = pd.read_csv(PROCESSED / "nusax-mt-test.csv", dtype=str, keep_default_na=False).rename(
                        columns={NUSAX_NAMES[lang]: "tgt_text", "indonesian": "ind_text"})
                if len(detail) != count or len(expected) != count or meta["count"] != count:
                    raise ValueError(f"{exp}/{lang}/{beam}: incomplete evaluation")
                for col in ("id", "tgt_text", "ind_text"):
                    if detail[col].tolist() != expected[col].tolist():
                        raise ValueError(f"{exp}/{lang}/{beam}: misaligned {col}")
                model = "indobart-multi-indobart-multi"
                if (folder / f"{model}-{lang}.txt").read_text(encoding="utf-8").splitlines() != detail.prediction.tolist():
                    raise ValueError("Prediction text and details differ")
                metrics, sigs = score(detail.prediction.tolist(), detail.ind_text.tolist())
                if sigs != meta["signatures"]:
                    raise ValueError("SacreBLEU signature mismatch")
                for name, value in metrics.items():
                    entry = log[(log.exp_id == exp) & (log.model == model) & (log.lang == lang) &
                                (log.config == config) & (log.metric_name == name)]
                    if len(entry) != 1 or not math.isclose(value, entry.iloc[0].value, abs_tol=5.1e-5):
                        raise ValueError(f"{exp}/{lang}/{beam}: score log mismatch")
                    if not math.isclose(value, meta["metrics"][name], abs_tol=1e-8):
                        raise ValueError("Evaluation metadata score mismatch")
                rows.append({"exp_id": exp, "dataset": dataset, "lang": lang, "beam": beam, "count": count,
                             "bleu": metrics["bleu"], "chrf++": metrics["chrf++"],
                             "seconds": meta["elapsed_seconds"], "sentences_per_second": meta["sentences_per_second"],
                             "batch_size": meta["batch_size"], "warmup_sentences": meta["warmup_sentences"],
                             "device_name": meta["device_name"], "dtype": meta["dtype"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "task2_b4_b6_summary.csv", index=False)
    write_json(RESULTS / "task2_b4_b6_verification.json", {"verified": True, "evaluations": len(rows),
               "total_predictions": int(summary['count'].sum()), "same_hardware": summary.device_name.nunique() == 1,
               "same_batch_size": summary.batch_size.nunique() == 1})
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
