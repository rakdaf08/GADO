"""Task 3 analysis artefacts (project-spec.md sections 6.6 and 6.8)."""

import json
import re

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from src.common.results import RESULTS, SEED
from src.task3_sentiment.datasets import NW_LANGS, get
from src.task3_sentiment.experiments import PREDS, RUNS
from src.task3_sentiment.predict import CANDIDATES

# reference palette (dataviz skill): blue sequential ramp, categorical slots in fixed order
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", RAMP)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
NEGATION = re.compile(r"\b(?:tidak|tak|bukan|belum|jangan|gak|nggak|enggak|ga|ndak|kagak|tdk|gk)\b", re.I)

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def results() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "task3_results.csv")


def best_run(names: list[str]) -> str:
    """Name of the run with the highest validation macro-F1 (same rule as predict.pick)."""
    def f1(n):
        hist = json.loads((RUNS / f"{n}.json").read_text(encoding="utf-8"))["history"]
        return max(h.get("valid_macro_f1", -1) for h in hist)
    return max([n for n in names if (RUNS / f"{n}.json").exists()], key=f1)


def top_features(k: int = 15) -> pd.DataFrame:
    rows = []
    for setting, train in [("2class-C-ind", "nw-ind-train"), ("3class-nusax-ind", "nx-ind-train")]:
        df = get(train)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True)
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
        clf.fit(vec.fit_transform(df.text), df.label)
        names = np.array(vec.get_feature_names_out())
        coefs = clf.coef_ if len(clf.classes_) > 2 else np.vstack([-clf.coef_[0], clf.coef_[0]])
        for cls, w in zip(clf.classes_, coefs):
            for rank, i in enumerate(np.argsort(-w)[:k], 1):
                rows.append((setting, cls, rank, names[i], round(float(w[i]), 4)))
    out = pd.DataFrame(rows, columns=["setting", "class", "rank", "feature", "weight"])
    out.to_csv(RESULTS / "task3_top_features.csv", index=False)
    return out


def _heat(ax, mat, xlabels, ylabels, fmt, vmin=None, vmax=None):
    im = ax.imshow(mat, cmap=SEQ, vmin=vmin, vmax=vmax)
    lo, hi = np.nanmin(mat) if vmin is None else vmin, np.nanmax(mat) if vmax is None else vmax
    for (i, j), v in np.ndenumerate(mat):
        if not np.isnan(v):
            dark = (v - lo) / max(hi - lo, 1e-9) > 0.55
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=9, color="white" if dark else INK)
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def confusion() -> dict:
    picks = {"2class": (best_run(CANDIDATES["C-ind"]), "nw-ind-test", ["negative", "positive"]),
             "3class": (best_run(CANDIDATES["3class"]), "nx-ind-test",
                        ["negative", "neutral", "positive"])}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [2, 3]})
    for ax, (key, (run, ds, labels)) in zip(axes, picks.items()):
        p = pd.read_csv(PREDS / run / f"{ds}.csv")
        cm = confusion_matrix(p.label, p.pred, labels=labels)
        share = cm / cm.sum(1, keepdims=True)
        _heat(ax, share, labels, labels, lambda v: f"{v:.0%}", 0, 1)
        for (i, j), c in np.ndenumerate(cm):
            ax.text(j, i + 0.28, f"n={c}", ha="center", va="center", fontsize=7,
                    color="white" if share[i, j] > 0.55 else INK2)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{key}: {run} on {ds}", fontsize=10, loc="left")
    fig.suptitle("Task 3 confusion matrices (row-normalised)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "task3_confusion_matrix.png", dpi=180)
    plt.close(fig)
    return {k: v[0] for k, v in picks.items()}


def c7_matrix(res: pd.DataFrame, model: str) -> pd.DataFrame:
    d = res[(res.exp_id == "C7") & (res.model == model) & (res.metric_name == "macro_f1")].copy()
    d["src"] = d.config.str.removeprefix("src=")
    return d.pivot_table(index="src", columns="lang", values="value").reindex(index=NW_LANGS, columns=NW_LANGS)


def transfer_matrix(res: pd.DataFrame) -> None:
    models = [m for m in ("nusabert", "indobert") if not c7_matrix(res, m).isna().all().all()]
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.2), squeeze=False)
    for ax, m in zip(axes[0], models):
        mat = c7_matrix(res, m)
        _heat(ax, mat.values, NW_LANGS, NW_LANGS, lambda v: f"{v:.2f}", 0.65, 0.9)
        ax.set_xlabel("target (test) language")
        ax.set_ylabel("source (train) language")
        ax.set_title(m, fontsize=10, loc="left")
    fig.suptitle("C7 zero-shot transfer, macro-F1 (diagonal = in-language)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "task3_transfer_matrix.png", dpi=180)
    plt.close(fig)


def lexical_overlap() -> pd.DataFrame:
    vocab = {l: set(re.findall(r"[a-z]+", " ".join(get(f"nw-{l}-train").text).lower())) for l in NW_LANGS}
    return pd.DataFrame([[len(vocab[a] & vocab[b]) / len(vocab[a] | vocab[b]) for b in NW_LANGS]
                         for a in NW_LANGS], index=NW_LANGS, columns=NW_LANGS)


def transfer_analysis(res: pd.DataFrame) -> pd.DataFrame:
    jac = lexical_overlap()
    rows = []
    for m in ("nusabert", "indobert"):
        mat = c7_matrix(res, m)
        for s in NW_LANGS:
            for t in NW_LANGS:
                if s != t and not np.isnan(mat.loc[s, t]):
                    rows.append({"model": m, "src": s, "tgt": t, "macro_f1": mat.loc[s, t],
                                 "in_language_f1": mat.loc[t, t], "drop": mat.loc[t, t] - mat.loc[s, t],
                                 "vocab_jaccard": round(jac.loc[s, t], 4)})
    out = pd.DataFrame(rows).sort_values(["model", "drop"], ascending=[True, False])
    out.to_csv(RESULTS / "task3_transfer_analysis.csv", index=False)
    return out


def fewshot_curve(res: pd.DataFrame) -> pd.DataFrame:
    d = res[(res.exp_id == "C9") & (res.metric_name == "macro_f1")].copy()
    if d.empty:
        return d
    d[["src", "n", "seed"]] = d.config.str.extract(r"src=(\w+)-n=(\d+)-seed=(\d+)")
    d["n"] = d.n.astype(int)
    agg = d.groupby(["lang", "src", "n"]).value.agg(["mean", "std", "count"]).reset_index()
    c7 = c7_matrix(res, "nusabert")
    zero = [{"lang": t, "src": s, "n": 0, "mean": c7.loc[s, t], "std": 0.0, "count": 1}
            for t in agg.lang.unique() for s in agg[agg.lang == t].src.unique() if s != "none"]
    agg = pd.concat([agg, pd.DataFrame(zero)], ignore_index=True).sort_values(["lang", "src", "n"])
    agg.to_csv(RESULTS / "task3_fewshot_curve.csv", index=False)

    targets = [t for t in NW_LANGS if t in set(agg.lang)]
    fig, axes = plt.subplots(1, len(targets), figsize=(4.4 * len(targets), 3.8), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], targets):
        sources = [s for s in NW_LANGS if s in set(agg[agg.lang == t].src)] + ["none"]
        ends = []
        for k, s in enumerate(sources):
            g = agg[(agg.lang == t) & (agg.src == s)]
            label = "no transfer" if s == "none" else f"from {s}"
            ax.errorbar(g.n, g["mean"], yerr=g["std"].fillna(0), color=SERIES[k], marker=MARKERS[k], ms=6,
                        lw=2, capsize=3, label=label)
            ends.append([g["mean"].iloc[-1], label])
        # direct labels at the line ends, pushed apart so converging lines stay readable
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.022)
        for y, label in ends:
            ax.annotate(label, (500, y), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK2)
        full = c7.loc[t, t]
        ax.axhline(full, color=INK2, lw=1, ls="--")
        ax.text(0, full + 0.01, f"full {t} data ({full:.2f})", fontsize=8, color=INK2)
        ax.set_xscale("symlog", linthresh=50)
        ax.set_xticks([0, 50, 100, 250, 500], ["0", "50", "100", "250", "500"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(-5, 900)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_title(f"target {t}", fontsize=10, loc="left")
        ax.set_xlabel(f"{t} training examples")
    axes[0][0].set_ylabel("macro-F1 (mean of 3 seeds)")
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("C9 few-shot: NusaBERT C-local, zero-shot model + n target examples", x=0.01, ha="left",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "task3_fewshot_curve.png", dpi=180)
    plt.close(fig)
    return agg


def error_tables(picks: dict) -> None:
    p = pd.read_csv(PREDS / picks["2class"] / "nw-ind-test.csv").merge(get("nw-ind-test")[["id", "text"]], on="id")
    wrong = p[p.label != p.pred].copy()
    wrong["has_negation"] = wrong.text.str.contains(NEGATION)
    wrong[wrong.has_negation].to_csv(RESULTS / "task3_error_negation.csv", index=False)
    neg_all = p.text.str.contains(NEGATION)
    print(f"C-ind errors: {len(wrong)}/{len(p)}; error rate with negation "
          f"{(p[neg_all].label != p[neg_all].pred).mean():.3f} vs without {(p[~neg_all].label != p[~neg_all].pred).mean():.3f}")

    q = pd.read_csv(PREDS / picks["3class"] / "nx-ind-test.csv").merge(get("nx-ind-test")[["id", "text"]], on="id")
    wq = q[q.label != q.pred].copy()
    wq["involves_neutral"] = (wq.label == "neutral") | (wq.pred == "neutral")
    wq.to_csv(RESULTS / "task3_error_neutral.csv", index=False)
    print(f"3-class errors: {len(wq)}/{len(q)}, involving neutral {wq.involves_neutral.mean():.1%}")


def main() -> None:
    res = results()
    feats = top_features()
    print(feats[feats.setting == "2class-C-ind"].groupby("class").feature.apply(lambda s: ", ".join(s[:8])).to_string())
    picks = confusion()
    print("chosen models:", picks)
    transfer_matrix(res)
    ta = transfer_analysis(res)
    for m, g in ta.groupby("model"):
        print(f"{m}: Spearman(drop, vocab overlap) = {g['drop'].corr(g.vocab_jaccard, method='spearman'):.3f}")
    fewshot_curve(res)
    error_tables(picks)


if __name__ == "__main__":
    main()
