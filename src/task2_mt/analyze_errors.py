"""Offline B1 error analysis and human-review material; never assigns human scores."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

from src.common.results import RESULTS
from src.data.config import CORE_LANGS, NUSAX_NAMES, PROCESSED, RAW, ROOT, SEED

RUN = RESULTS / "task2_preds/B1-indobart-multi-indobart-multi-nusawrites-test-beam5"
WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
NOISE = re.compile(r"https?://\S+|www\.\S+|\[[^\]]+\]|[@#]\S+", re.IGNORECASE)
CATEGORIES = ["untranslated", "hallucination", "truncation", "repetition",
              "wrong_meaning", "acceptable_reference_difference"]


def tokens(text):
    return WORD.findall(NOISE.sub(" ", text).casefold())


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def b1_log_digest(log=None):
    # New B2/B3/B5 rows must not invalidate an analysis of unchanged B1 rows.
    from src.common.results import KEY
    if log is None:
        log = pd.read_csv(RESULTS / "task2_results.csv")
    selected = log[(log.exp_id == "B1") & log.lang.isin(CORE_LANGS)]
    canonical = selected[KEY + ["value", "seed"]].sort_values(KEY).to_csv(index=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def editable_csv(frame, path, keys, editable):
    """Preserve existing review work; refuse to silently change its population."""
    if path.exists():
        old = read(path)
        if old.duplicated(keys).any() or set(map(tuple, old[keys].values)) != set(map(tuple, frame[keys].astype(str).values)):
            raise ValueError(f"Review population changed: archive {path} before regenerating")
        for column in editable:
            if column not in old:
                raise ValueError(f"Missing review field {column} in {path}")
        # Join by identity rather than spreadsheet row order.
        saved = old[keys + editable]
        base = frame.drop(columns=editable).copy()
        for key in keys:
            base[key] = base[key].astype(str)
        frame = base.merge(saved, on=keys, how="left", validate="one_to_one")
    frame.to_csv(path, index=False)


def load_language(lang):
    detail = read(RUN / f"{lang}-details.csv")
    expected = read(PROCESSED / "mt" / f"{lang}-test.csv")
    if len(detail) != 2000 or detail.id.duplicated().any():
        raise ValueError(f"Unexpected {lang} prediction population")
    for column in ("id", "tgt_text", "ind_text"):
        if detail[column].tolist() != expected[column].tolist():
            raise ValueError(f"{lang} predictions are not aligned with test {column}")
    for column, model in (("nllb_prediction", "nllb-600m-zeroshot"), ("copy_prediction", "copy-input")):
        lines = (RESULTS / "task2_preds" / f"{model}-{lang}.txt").read_text(encoding="utf-8").splitlines()
        if len(lines) != len(detail):
            raise ValueError(f"Incomplete {model}/{lang}")
        detail[column] = lines
    if detail.copy_prediction.tolist() != detail.tgt_text.map(lambda s: s.replace("\n", " ")).tolist():
        raise ValueError(f"Copy baseline order mismatch for {lang}")
    detail["copy_prediction"] = detail.tgt_text
    # Positional NLLB predictions have no saved IDs: verify their corpus scores
    # against the original B1 log and disclose this remaining provenance limit.
    from src.task2_mt.evaluate import score
    log = pd.read_csv(RESULTS / "task2_results.csv")
    metrics, _ = score(detail.nllb_prediction.tolist(), detail.ind_text.tolist())
    for metric, value in metrics.items():
        match = log[(log.exp_id == "B1") & (log.model == "nllb-600m-zeroshot") &
                    (log.lang == lang) & (log.metric_name == metric)]
        if len(match) != 1 or abs(match.iloc[0].value - value) > 0.000051:
            raise ValueError(f"NLLB {lang} scores do not match the B1 log")
    detail.insert(0, "lang", lang)
    return detail


def build_vocabulary():
    vocabulary, files = set(), []
    for lang in CORE_LANGS:
        train = PROCESSED / "mt" / f"{lang}-train.csv"
        lexicon = RAW / f"nusax-lexicon-{NUSAX_NAMES[lang]}.csv"
        files.extend([train, lexicon])
        for path in (train, lexicon):
            for text in read(path).ind_text if path == train else read(path).indonesian:
                vocabulary.update(tokens(text))
    return vocabulary, files


def add_scores(frame, vocabulary):
    chrf = CHRF(word_order=2)
    lower_chrf = CHRF(word_order=2, lowercase=True)
    for prefix, column in (("indobart", "prediction"), ("nllb", "nllb_prediction"), ("copy", "copy_prediction")):
        frame[f"{prefix}_chrfpp"] = [chrf.sentence_score(hyp, [ref]).score
                                      for hyp, ref in zip(frame[column], frame.ind_text)]
        frame[f"{prefix}_chrfpp_lowercase"] = [lower_chrf.sentence_score(hyp, [ref]).score
                                                for hyp, ref in zip(frame[column], frame.ind_text)]
    frame["case_sensitivity_gap"] = frame.indobart_chrfpp_lowercase - frame.indobart_chrfpp
    frame["source_words"] = frame.tgt_text.map(lambda s: len(s.split()))
    frame["output_tokens"] = frame.prediction.map(lambda s: len(tokens(s)))
    frame["oov_tokens"] = frame.prediction.map(lambda s: sum(t not in vocabulary for t in tokens(s)))
    frame["oov_examples"] = frame.prediction.map(lambda s: " | ".join(sorted(set(tokens(s)) - vocabulary)))
    frame["nllb_advantage"] = frame.nllb_chrfpp - frame.indobart_chrfpp
    frame["copy_advantage"] = frame.copy_chrfpp - frame.indobart_chrfpp
    frame["nllb_advantage_lowercase"] = frame.nllb_chrfpp_lowercase - frame.indobart_chrfpp_lowercase
    frame["copy_advantage_lowercase"] = frame.copy_chrfpp_lowercase - frame.indobart_chrfpp_lowercase
    frame["copy_exact_reference"] = frame.copy_prediction == frame.ind_text
    normalize = lambda s: " ".join(s.casefold().split())
    frame["copy_normalized_reference"] = frame.copy_prediction.map(normalize) == frame.ind_text.map(normalize)
    frame["model_normalized_reference"] = frame.prediction.map(normalize) == frame.ind_text.map(normalize)
    return frame


def plot_length(frame, binned):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharex=True, sharey=True)
    for ax, lang, label in zip(axes, CORE_LANGS, ("Jawa", "Sunda", "Minang")):
        data = frame[frame.lang == lang]
        ax.scatter(data.source_words, data.indobart_chrfpp, s=8, color="#30649b", alpha=.15, rasterized=True)
        bands = binned[binned.lang == lang]
        ax.plot(bands.mean_source_words, bands.mean_chrfpp, "o-", color="#a45d0a", linewidth=2,
                label="Rata-rata per kelompok panjang")
        for band in bands.itertuples():
            ax.annotate(f"n={band.count}", (band.mean_source_words, band.mean_chrfpp),
                        xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8,
                        color="#754107")
        ax.set_title(f"{label} (n={len(data):,})")
        ax.set_xlabel("Panjang sumber (token whitespace)")
        ax.set_ylim(0, 103)
        ax.grid(axis="y", color="#e8e8e8", linewidth=.6)
    axes[0].set_ylabel("chrF++ per kalimat (0–100)")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Panjang kalimat dan kualitas IndoBART — NusaWrites test", fontsize=14)
    fig.text(.5, .01, "chrF++ case-sensitive. Titik: kalimat; garis: rerata kelompok panjang tetap. Kelompok n kecil tidak mewakili tren yang pasti.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .94))
    fig.savefig(RESULTS / "task2_length_quality.png", dpi=180)
    fig.savefig(RESULTS / "task2_length_quality.svg")
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    human = RESULTS / "task2_human_eval"
    human.mkdir(exist_ok=True)
    vocabulary, vocabulary_files = build_vocabulary()
    detail = add_scores(pd.concat([load_language(l) for l in CORE_LANGS], ignore_index=True), vocabulary)
    detail.to_csv(RESULTS / "task2_sentence_analysis.csv", index=False)
    summary = []
    oov_counts = []
    for lang in CORE_LANGS:
        data = detail[detail.lang == lang]
        denominator = int(data.output_tokens.sum())
        summary.append({"lang": lang, "sentences": len(data),
                        "mean_sentence_chrfpp": data.indobart_chrfpp.mean(),
                        "mean_sentence_chrfpp_lowercase": data.indobart_chrfpp_lowercase.mean(),
                        "nllb_better_sentences": int((data.nllb_advantage > 1e-8).sum()),
                        "copy_better_sentences": int((data.copy_advantage > 1e-8).sum()),
                        "nllb_better_lowercase": int((data.nllb_advantage_lowercase > 1e-8).sum()),
                        "copy_better_lowercase": int((data.copy_advantage_lowercase > 1e-8).sum()),
                        "copy_exact_reference_sentences": int(data.copy_exact_reference.sum()),
                        "copy_normalized_reference_sentences": int(data.copy_normalized_reference.sum()),
                        "copy_already_correct_changed": int((data.copy_normalized_reference & ~data.model_normalized_reference).sum()),
                        "output_tokens": denominator, "oov_tokens": int(data.oov_tokens.sum()),
                        "oov_token_percent": 100 * data.oov_tokens.sum() / denominator})
        counts = Counter(t for text in data.prediction for t in tokens(text) if t not in vocabulary)
        oov_counts.extend({"lang": lang, "token": t, "count": n} for t, n in counts.most_common())
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / "task2_error_summary.csv", index=False)
    pd.DataFrame(oov_counts).to_csv(RESULTS / "task2_oov_tokens.csv", index=False)
    pd.DataFrame({"token": sorted(vocabulary)}).to_csv(RESULTS / "task2_reference_vocabulary.csv", index=False)

    bands = pd.cut(detail.source_words, [0, 10, 20, 30, 50, 80, float("inf")],
                   labels=["1–10", "11–20", "21–30", "31–50", "51–80", "81+"])
    binned = detail.assign(length_band=bands).groupby(["lang", "length_band"], observed=True).agg(
        count=("id", "size"), mean_source_words=("source_words", "mean"),
        mean_chrfpp=("indobart_chrfpp", "mean"), median_chrfpp=("indobart_chrfpp", "median")).reset_index()
    binned.to_csv(RESULTS / "task2_length_quality.csv", index=False)
    plot_length(detail, binned)

    worst = detail.sort_values(["indobart_chrfpp", "lang", "id"], kind="stable").head(50).copy()
    worst.insert(0, "rank", range(1, 51))
    review_fields = ["suggested_category", "suggested_note", "reviewer", "manual_category", "manual_note", "review_status"]
    for field in review_fields:
        worst[field] = "pending" if field == "review_status" else ""
    editable_csv(worst, RESULTS / "task2_error_taxonomy.csv", ["lang", "id"], review_fields)
    taxonomy_path = RESULTS / "task2_error_taxonomy.csv"
    taxonomy = read(taxonomy_path)
    draft_path = Path(__file__).with_name("error_review_draft.json")
    drafts = json.loads(draft_path.read_text(encoding="utf-8"))
    for i, row in taxonomy.iterrows():
        draft = drafts.get(f"{row.lang}:{row.id}")
        if draft and not row.suggested_category and not row.suggested_note:
            taxonomy.loc[i, ["suggested_category", "suggested_note"]] = draft
    taxonomy.to_csv(taxonomy_path, index=False)
    detail.sort_values(["indobart_chrfpp_lowercase", "lang", "id"]).head(50).to_csv(
        RESULTS / "task2_worst_lowercase.csv", index=False)

    examples = []
    for lang in CORE_LANGS:
        data = detail[detail.lang == lang]
        for kind, column in (("nllb_better", "nllb_advantage"), ("copy_better", "copy_advantage"),
                             ("nllb_better_lowercase", "nllb_advantage_lowercase"),
                             ("copy_better_lowercase", "copy_advantage_lowercase")):
            chosen = data[data[column] > 1e-8].sort_values([column, "id"], ascending=[False, True]).head(10).copy()
            chosen.insert(0, "case_type", kind)
            examples.append(chosen)
    pd.concat(examples, ignore_index=True).to_csv(RESULTS / "task2_comparison_examples.csv", index=False)
    detail[(detail.copy_advantage_lowercase > 1e-8) & (detail.copy_chrfpp_lowercase >= 80)].sort_values(
        ["lang", "copy_advantage_lowercase"], ascending=[True, False]).to_csv(
            RESULTS / "task2_copy_damage_candidates.csv", index=False)

    # Paired sample: the same 50 content IDs across all three languages.
    pools = [set(detail.loc[detail.lang == lang, "id"]) for lang in CORE_LANGS]
    if not all(p == pools[0] for p in pools):
        raise ValueError("Paired human-evaluation sampling requires identical language ID pools")
    ids = np.random.default_rng(SEED).choice(sorted(pools[0]), size=50, replace=False).tolist()
    samples = []
    for lang in CORE_LANGS:
        chosen = detail[detail.lang == lang].set_index("id").loc[ids].reset_index()
        chosen = chosen[["lang", "id", "tgt_text", "ind_text", "prediction"]]
        chosen.insert(0, "sample_id", [f"{lang}-{i:03}" for i in range(1, 51)])
        samples.append(chosen)
    sample = pd.concat(samples, ignore_index=True)
    sample.to_csv(human / "samples.csv", index=False)
    for rater in ("A", "B", "C"):
        sheet = sample.copy()
        sheet["rater"] = rater
        fields = ["adequacy_1_5", "fluency_1_5", "cannot_assess_adequacy", "notes"]
        for field in fields:
            sheet[field] = ""
        editable_csv(sheet, human / f"ratings_{rater}.csv", ["sample_id", "rater"], fields)

    inputs = vocabulary_files + [draft_path]
    for lang in CORE_LANGS:
        inputs.extend([RUN / f"{lang}-details.csv", PROCESSED / "mt" / f"{lang}-test.csv",
                       RESULTS / "task2_preds" / f"nllb-600m-zeroshot-{lang}.txt",
                       RESULTS / "task2_preds" / f"copy-input-{lang}.txt"])
    manifest = {"seed": SEED, "dataset": "nusawrites-test", "sentences": len(detail),
                "metric": "sentence chrF++, sacrebleu CHRF(word_order=2)",
                "sensitivity_metric": "CHRF(word_order=2, lowercase=True); supplemental only, does not replace B1 scores",
                "sacrebleu_version": __import__("sacrebleu").__version__,
                "worst_selection": "50 global lowest sentence chrF++; tie-break language then ID",
                "human_selection": "50 random shared IDs without replacement; identical content across languages",
                "human_samples": len(sample), "human_scores_generated": False,
                "suggested_labels": "AI-assisted draft from reading source/reference/prediction; all require human review; manual fields left blank",
                "taxonomy_categories": CATEGORIES, "vocabulary_size": len(vocabulary),
                "vocabulary_definition": "lowercase lexical tokens in clean MT train Indonesian references + NusaX Indonesian lexicons; no valid/test",
                "oov_limitation": "corpus-vocabulary proxy, not a complete Indonesian dictionary; proper names, English, slang and valid inflections may count as OOV",
                "nllb_alignment_limitation": "legacy positional text files lack IDs; length and B1 corpus scores verified, order inherited from original evaluation",
                "b1_log_sha256": b1_log_digest(),
                "input_sha256": {str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in inputs}}
    (RESULTS / "task2_error_analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Prepared 50 worst cases, {len(sample)} human-review samples; no human ratings generated")


if __name__ == "__main__":
    main()
