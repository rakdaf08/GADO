"""End-to-end experiments E1-E4 and the joint analysis (project-spec.md section 7)."""

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score

from src.common.results import RESULTS, log_results
from src.pipeline.run_pipeline import LID_CONF_THRESHOLD
from src.task2_mt.predict import DEFAULT_MODEL_DIR, SUPPORTED_LANGS
from src.task3_sentiment.datasets import get
from src.task3_sentiment.evaluate import GRID, NEGATION, SERIES, SURFACE

LANGS = ["jav", "sun", "min", "mad", "btk"]
CONFIGS = {"E1": "oracle: human ind_text -> C-ind",
           "E2": "gold lang -> MT -> C-ind (C-local if MT lacks the lang)",
           "E3": "local text -> C-local",
           "E4": "predicted lang -> MT -> C-ind (C-local if MT lacks the lang)"}
CACHE = RESULTS / "e2e_translations.csv"
CHUNK = 64


def load_test() -> pd.DataFrame:
    ind = get("nw-ind-test").set_index("id").text
    frames = []
    for lang in LANGS:
        d = get(f"nw-{lang}-test").rename(columns={"text": "local"})
        d["ind"], d["lang"] = d.id.map(ind), lang
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def identify(df: pd.DataFrame) -> None:
    from src.task1_lid.predict import sentence_model
    from src.task1_lid.sentence import LABELS
    p = sentence_model().predict_proba(df.local.tolist())
    df["lid"] = [LABELS[i] for i in p.argmax(1)]
    df["lid_conf"] = p.max(1).round(4)


def translations(pairs: pd.DataFrame) -> pd.DataFrame:
    """Translate (src, local) pairs missing from the cache; the cache is appended chunk by chunk."""
    done = pd.read_csv(CACHE, keep_default_na=False) if CACHE.exists() else pd.DataFrame(columns=["src", "local", "translation"])
    todo = pairs.drop_duplicates().merge(done[["src", "local"]], how="left", indicator=True)
    todo = todo[todo._merge == "left_only"]
    if len(todo):
        from src.task2_mt.indobart import generate_texts
        from src.task2_mt.predict import load_translator
        model_dir = Path(os.environ.get("GADO_MT_MODEL_DIR", str(DEFAULT_MODEL_DIR)))
        model, tok, settings = load_translator(model_dir)
        if settings.get("smoke_test") or settings.get("data_regime") == "b5-leaky":
            raise ValueError(f"{model_dir} is not a model for end-to-end evaluation")
        for src, group in todo.groupby("src"):
            texts = group.local.tolist()
            for i in range(0, len(texts), CHUNK):
                part = texts[i:i + CHUNK]
                out = generate_texts(part, src, tok, model, batch_size=16, beam=settings["beam"],
                                     max_length=settings["max_length"])
                pd.DataFrame({"src": src, "local": part, "translation": out}).to_csv(
                    CACHE, mode="a", header=not CACHE.exists(), index=False)
                print(f"translated {src} {i + len(part)}/{len(texts)}", flush=True)
        done = pd.read_csv(CACHE, keep_default_na=False)
    return done.drop_duplicates(["src", "local"])


def route(df: pd.DataFrame, lang_col: str, mt: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Input text and sentiment model for each row, following run_pipeline.run()."""
    m = df[[lang_col, "local"]].rename(columns={lang_col: "src"}).merge(mt, how="left", on=["src", "local"])
    lang = df[lang_col].values
    text = np.where(np.isin(lang, list(SUPPORTED_LANGS)), m.translation.values, df.local.values)
    role = np.where((lang == "ind") | np.isin(lang, list(SUPPORTED_LANGS)), "ind", "local")
    return pd.Series(text, index=df.index), pd.Series(role, index=df.index)


def classify_all(text: pd.Series, role: pd.Series, labels: pd.Series) -> tuple[pd.Series, pd.Series, str]:
    from src.task3_sentiment.predict import classify_batch
    pred, p_true, models = pd.Series(index=text.index, dtype=object), pd.Series(index=text.index, dtype=float), set()
    for r in role.unique():
        idx = role[role == r].index
        uniq = text[idx].unique().tolist()
        out = dict(zip(uniq, classify_batch(uniq, lang="ind" if r == "ind" else "jav")))
        pred[idx] = [out[t]["label"] for t in text[idx]]
        p_true[idx] = [out[t]["probs"][y] for t, y in zip(text[idx], labels[idx])]
        models.update(o["model"] for o in out.values())
    return pred, p_true, "+".join(sorted(models))


def scores(y, p) -> dict:
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"), "n": len(y)}


def chrf(hyps, refs) -> np.ndarray:
    from sacrebleu.metrics import CHRF
    metric = CHRF(word_order=2)
    return np.array([metric.sentence_score(h, [r]).score for h, r in zip(hyps, refs)])


def plot_chrf(df: pd.DataFrame) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bins = np.arange(0, 101, 10)
    rows = []
    for color, lang in zip(SERIES, sorted(SUPPORTED_LANGS, key=LANGS.index)):
        d = df[df.lang == lang]
        ax.scatter(d.chrf, d.p_true_E2, s=6, color=color, alpha=0.12, linewidths=0)
        mid = d.groupby(pd.cut(d.chrf, bins), observed=True).agg(x=("chrf", "mean"), y=("p_true_E2", "mean"),
                                                                  n=("chrf", "size"))
        mid = mid[mid.n >= min(20, max(len(d) // 20, 2))]
        ax.plot(mid.x, mid.y, color=color, lw=2, marker="o", ms=5, label=lang)
        rho = spearmanr(d.chrf, d.p_true_E2).statistic
        rows.append({"lang": lang, "spearman_chrf_vs_p_true": round(rho, 3), "mean_chrf": round(d.chrf.mean(), 1)})
    ax.set_xlabel("sentence chrF++ of the MT output (reference: human ind_text)")
    ax.set_ylabel("E2 probability of the true label")
    ax.set_xlim(0, 105)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Translation quality vs sentiment confidence (dots: sentences, lines: mean per chrF++ bin)",
                 x=0.01, ha="left", fontsize=11)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(RESULTS / "e2e_chrf_vs_prob.png", dpi=160)
    plt.close(fig)
    return pd.DataFrame(rows)


def words(text: str) -> set[str]:
    text = re.sub(r"https?://\S+|www\.\S+|[@#]\w+", " ", text.lower())
    return set(re.findall(r"[^\W\d_]+", text))


def error_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Sentences right in E1 but wrong in E2 (MT languages only), most confident errors first."""
    d = df[df.lang.isin(SUPPORTED_LANGS) & (df.pred_E1 == df.label) & (df.pred_E2 != df.label)].copy()
    neg_ref = d.ind.str.contains(NEGATION)
    neg_mt = d.text_E2.str.contains(NEGATION)
    copied = []
    for src, out in zip(d.local, d.text_E2):
        a, b = words(src), words(out)
        copied.append(len(a & b) / max(len(b), 1))
    d["hint"] = np.select([neg_ref & ~neg_mt, ~neg_ref & neg_mt, np.array(copied) > 0.5],
                          ["negation lost", "negation added", "mostly untranslated"], "")
    path = RESULTS / "e2e_error_cases.csv"
    d["category"], d["note"] = "", ""
    if path.exists():
        # keep manual labels from earlier runs
        old = pd.read_csv(path, keep_default_na=False).reindex(columns=["id", "lang", "category", "note"], fill_value="")
        old = old.set_index(["id", "lang"])
        key = pd.MultiIndex.from_arrays([d.id, d.lang])
        d["category"] = old.category.reindex(key).fillna("").values
        d["note"] = old.note.reindex(key).fillna("").values
    cols = ["id", "lang", "label", "pred_E2", "p_true_E1", "p_true_E2", "chrf", "local", "ind", "text_E2", "hint",
            "category", "note"]
    out = d.sort_values("p_true_E2")[cols].rename(columns={"text_E2": "translation"})
    out.to_csv(path, index=False)
    return out


def lid_analysis(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lang, d in df.groupby("lang", sort=False):
        wrong4 = d.pred_E4 != d.label
        lid_wrong = d.lid != d.lang
        flagged = d.lid_conf < LID_CONF_THRESHOLD
        rows.append({"lang": lang, "lid_accuracy": round(1 - lid_wrong.mean(), 4),
                     "lid_flagged": int(flagged.sum()),
                     "e4_errors": int(wrong4.sum()),
                     "e4_errors_lid_wrong": int((wrong4 & lid_wrong).sum()),
                     "e4_errors_caused_by_lid": int((wrong4 & lid_wrong & (d.pred_E2 == d.label)).sum()),
                     "e4_fixed_by_lid": int((~wrong4 & (d.pred_E2 != d.label)).sum()),
                     "top_wrong_guess": d[lid_wrong].lid.value_counts().head(3).to_dict()})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "e2e_lid_errors.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E1-E4 and the joint analysis")
    ap.add_argument("--translate-only", action="store_true", help="fill the translation cache and stop")
    ap.add_argument("--limit", type=int, help="smoke test: first N sentences per language")
    args = ap.parse_args()

    df = load_test()
    if args.limit:
        df = df.groupby("lang", sort=False).head(args.limit).reset_index(drop=True)
    identify(df)
    need = pd.concat([df[df.lang.isin(SUPPORTED_LANGS)][["lang", "local"]].rename(columns={"lang": "src"}),
                      df[df.lid.isin(SUPPORTED_LANGS)][["lid", "local"]].rename(columns={"lid": "src"})])
    mt = translations(need)
    if args.translate_only:
        return

    inputs = {"E1": (df.ind, pd.Series("ind", index=df.index)),
              "E2": route(df, "lang", mt),
              "E3": (df.local, pd.Series("local", index=df.index)),
              "E4": route(df, "lid", mt)}
    summary = []
    for exp, (text, role) in inputs.items():
        df[f"text_{exp}"] = text
        df[f"pred_{exp}"], df[f"p_true_{exp}"], model = classify_all(text, role, df.label)
        for lang, d in [*df.groupby("lang", sort=False), ("all", df)]:
            s = scores(d.label, d[f"pred_{exp}"])
            log_results("e2e", exp, model, lang, CONFIGS[exp], {k: s[k] for k in ("accuracy", "macro_f1")})
            summary.append({"exp": exp, "lang": lang, **s})

    mt_rows = df.lang.isin(SUPPORTED_LANGS)
    df["chrf"] = np.nan
    df.loc[mt_rows, "chrf"] = chrf(df.text_E2[mt_rows], df.ind[mt_rows]).round(1)
    df.drop(columns=["text_E1", "text_E3"]).to_csv(RESULTS / "e2e_preds.csv", index=False)

    table = pd.DataFrame(summary).pivot(index="lang", columns="exp", values="macro_f1").reindex(LANGS + ["all"])
    table["mt_cost (E1-E2)"] = table.E1 - table.E2
    table["lid_cost (E2-E4)"] = table.E2 - table.E4
    table["pipeline_gain (E2-E3)"] = table.E2 - table.E3
    table.round(4).to_csv(RESULTS / "e2e_summary.csv")
    corr = plot_chrf(df[mt_rows])
    cases = error_cases(df)
    lid = lid_analysis(df)

    print("macro-F1 per configuration")
    print(table.round(3).to_string())
    print("\nchrF++ vs probability of the true label (E2)")
    print(corr.to_string(index=False))
    print("\nLID impact on E4")
    print(lid.drop(columns="top_wrong_guess").to_string(index=False))
    print(f"\n{len(cases)} sentences right in E1 but wrong in E2, saved results/e2e_error_cases.csv")
    print(cases.hint.replace("", "no hint").value_counts().to_string())


if __name__ == "__main__":
    main()
