"""Task 1 experiments A2-A6, A8, A9 and error analysis (project-spec.md 4.5, 4.6).

Usage:
    python -m src.task1_lid.evaluate a2        # char n-gram range, LinearSVC and NB
    python -m src.task1_lid.evaluate a3        # accuracy by sentence length
    python -m src.task1_lid.evaluate a4        # class imbalance: as-is / subsample / class weight
    python -m src.task1_lid.evaluate a5        # out-of-domain identifikasi_bahasa (jav, ind)
    python -m src.task1_lid.evaluate a5b       # same, after adding N tweets to training
    python -m src.task1_lid.evaluate a6        # code_mixed_jv_id prediction distribution
    python -m src.task1_lid.evaluate a8        # calibration, ECE, confidence and is_mixed thresholds
    python -m src.task1_lid.evaluate a9        # raw vs encoding vs full cleaning
    python -m src.task1_lid.evaluate errors    # confusion matrix, short sentences, ambiguity
    python -m src.task1_lid.evaluate all

A3, A5, A6, A8 and A9 run for every model under models/task1/sentence/
(including nusabert-base). Probabilities
are cached as {set}_probs.csv in each model folder, see eval_sets.py.

Figures: results/task1_confusion_matrix.png, results/task1_calibration.png.
A8 writes results/task1_thresholds.json, which predict.py reads for is_mixed.
"""

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.common.results import RESULTS, SEED, log_results
from src.data.config import NUSAWRITES_LANGS, PROCESSED
from src.task1_lid.eval_sets import eval_sets
from src.task1_lid.sentence import LABELS, MODELS_DIR, load, softmax
from src.task1_lid.train import build, load_splits, scores

TASK = "task1"
THRESHOLDS = RESULTS / "task1_thresholds.json"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed categorical order
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
NICE = {"char-tfidf-linearsvc": "TF-IDF + LinearSVC", "char-tfidf-nb": "TF-IDF + NB",
        "fasttext": "fastText", "nusabert-base": "NusaBERT-base"}


def trained_models() -> list[str]:
    order = ["char-tfidf-linearsvc", "fasttext", "char-tfidf-nb", "nusabert-base"]
    have = {p.name for p in MODELS_DIR.iterdir() if p.is_dir() and not p.name.startswith("_")}
    return [m for m in order if m in have]


def best_model() -> str:
    return json.loads((MODELS_DIR / "best.json").read_text(encoding="utf-8"))["name"]


_SETS: dict = {}


def get_set(key: str) -> pd.DataFrame:
    if key not in _SETS:
        _SETS.update(eval_sets([key]))
    return _SETS[key]


def probs_for(model: str, key: str) -> np.ndarray:
    """(n, 12) probabilities of `model` on eval set `key`, cached next to the model."""
    df = get_set(key)
    path = MODELS_DIR / model / f"{key}_probs.csv"
    if path.exists():
        cached = pd.read_csv(path)
        # match on id: row order can differ between machines
        if len(cached) == len(df) and cached["id"].is_unique and set(cached["id"]) == set(df["id"]):
            cached = cached.set_index("id").loc[df["id"]]
            assert (cached["label"].values == df["label"].values).all(), f"labels differ in {path}"
            return cached[LABELS].values
    m = load(MODELS_DIR / model)
    p = m.predict_proba(df["text"].fillna("").tolist())
    out = df[["id", "label"]].copy()
    out["pred"] = [LABELS[i] for i in p.argmax(1)]
    out[LABELS] = p.round(5)
    out.to_csv(path, index=False)
    return p


def temperature_of(model: str) -> float:
    for f in ("lid_config.json", "config.json"):
        p = MODELS_DIR / model / f
        if p.exists():
            cfg = json.loads(p.read_text(encoding="utf-8"))
            if "temperature" in cfg:
                return cfg["temperature"]
    return 1.0


def pred_labels(p: np.ndarray) -> np.ndarray:
    return np.array(LABELS)[p.argmax(1)]


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def a2() -> None:
    data = load_splits()
    print(f"{'model':<22}{'ngram':<8}{'valid F1':>9}{'test acc':>10}{'test F1':>9}")
    for kind in ("svm", "nb"):
        for ng in ((2, 3), (2, 5), (3, 6)):
            m = build(kind, ng).fit(data["train"]["text"], data["train"]["label"])
            v = scores(data["valid"]["label"], m.pipe.predict(data["valid"]["text"]))
            t = scores(data["test"]["label"], m.pipe.predict(data["test"]["text"]))
            log_results(TASK, "A2", m.name, "all", f"char_wb-{ng[0]}-{ng[1]}",
                        {**t, "valid_macro_f1": v["macro_f1"]})
            print(f"{m.name:<22}{ng[0]}-{ng[1]:<6}{v['macro_f1']:>9.4f}{t['accuracy']:>10.4f}{t['macro_f1']:>9.4f}")


def a4() -> None:
    data = load_splits()
    train = data["train"]
    smallest = train["label"].value_counts().min()
    variants = {
        "as-is": (train, None),
        f"subsample-{smallest}": (train.groupby("label", group_keys=False).sample(smallest, random_state=SEED), None),
        "class-weight": (train, "balanced"),
    }
    per_class = {}
    for name, (df, cw) in variants.items():
        m = build("svm", class_weight=cw).fit(df["text"], df["label"])
        pred = m.pipe.predict(data["test"]["text"])
        res = scores(data["test"]["label"], pred)
        f1s = f1_score(data["test"]["label"], pred, labels=LABELS, average=None)
        log_results(TASK, "A4", m.name, "all", name, {**res, "train_rows": len(df)})
        for lang, f in zip(LABELS, f1s):
            log_results(TASK, "A4", m.name, lang, name, {"f1": f})
        per_class[name] = f1s
        print(f"{name:<16} train {len(df):>6}  acc {res['accuracy']:.4f}  macroF1 {res['macro_f1']:.4f}")
    t = pd.DataFrame(per_class, index=LABELS)
    t.loc["macro"] = t.mean()
    print("\nper-class F1 (LinearSVC, test)\n" + t.round(4).to_string())


def length_bucket(texts) -> np.ndarray:
    n = np.array([len(str(t).split()) for t in texts])
    return np.where(n < 5, "<5", np.where(n <= 15, "5-15", ">15"))


def a3() -> None:
    test = get_set("test")
    buckets = length_bucket(test["text"])
    print("test sentences per bucket:", dict(Counter(buckets)))
    rows = {}
    for model in trained_models():
        pred = pred_labels(probs_for(model, "test"))
        for b in ("<5", "5-15", ">15"):
            mask = buckets == b
            res = {**scores(test["label"][mask], pred[mask]), "n": int(mask.sum())}
            log_results(TASK, "A3", model, "all", f"len{b}", res)
            rows[(model, b)] = res
    t = pd.DataFrame(rows).T[["accuracy", "macro_f1", "n"]]
    print(t.round(4).to_string())


def _ood_scores(df: pd.DataFrame, p: np.ndarray) -> dict:
    pred = pred_labels(p)
    sub = p[:, [LABELS.index("jav"), LABELS.index("ind")]]
    restricted = np.where(sub.argmax(1) == 0, "jav", "ind")
    return {"accuracy": accuracy_score(df["label"], pred),
            "macro_f1": f1_score(df["label"], pred, labels=["jav", "ind"], average="macro", zero_division=0),
            "acc_jav_ind_only": accuracy_score(df["label"], restricted),
            "share_other_lang": float(1 - np.isin(pred, ["jav", "ind"]).mean()),
            "mean_confidence": float(p.max(1).mean())}


def a5() -> None:
    df = get_set("idb-full")
    test = get_set("test")
    print(f"identifikasi_bahasa jav+ind: {len(df)} rows {dict(df.label.value_counts())}")
    for model in trained_models():
        p = probs_for(model, "idb-full")
        res = _ood_scores(df, p)
        tp = probs_for(model, "test")
        mask = test["label"].isin(["jav", "ind"]).values
        res["in_domain_acc_jav_ind"] = accuracy_score(test["label"][mask], pred_labels(tp)[mask])
        log_results(TASK, "A5", model, "jav+ind", "identifikasi_bahasa", res)
        for lang in ("jav", "ind"):
            m = (df["label"] == lang).values
            log_results(TASK, "A5", model, lang, "identifikasi_bahasa",
                        {"accuracy": accuracy_score(df["label"][m], pred_labels(p)[m])})
        wrong = Counter(pred_labels(p)[pred_labels(p) != df["label"].values])
        print(f"{model:<22} acc {res['accuracy']:.4f} (NusaWrites jav+ind {res['in_domain_acc_jav_ind']:.4f})  "
              f"jav/ind-only {res['acc_jav_ind_only']:.4f}  other-lang {res['share_other_lang']:.3f}  "
              f"wrong as {dict(wrong.most_common(4))}")


def a5b() -> None:
    """A5 follow-up: add N identifikasi_bahasa tweets to the LinearSVC training data.
    The tweets come from a fixed pool of 5,000; the remaining tweets are the test set."""
    idb = get_set("idb-full").sample(frac=1, random_state=SEED).reset_index(drop=True)
    pool, rest = idb.iloc[:5000], idb.iloc[5000:]
    data = load_splits()
    cm = get_set("codemix-full")
    print(f"pool {len(pool)}, held-out {len(rest)} {dict(rest.label.value_counts())}")
    sizes, rows = (0, 100, 500, 2000, 5000), []
    for n in sizes:
        train = pd.concat([data["train"][["text", "label"]], pool.iloc[:n][["text", "label"]]])
        m = build("svm").fit(train["text"], train["label"])
        pred = m.pipe.predict(rest["text"].fillna(""))
        y = rest["label"].values
        res = {"accuracy": accuracy_score(y, pred),
               "acc_jav": accuracy_score(y[y == "jav"], pred[y == "jav"]),
               "acc_ind": accuracy_score(y[y == "ind"], pred[y == "ind"]),
               "share_other_lang": float(1 - np.isin(pred, ["jav", "ind"]).mean()),
               "nusawrites_macro_f1": f1_score(data["test"]["label"], m.pipe.predict(data["test"]["text"]), average="macro"),
               "codemix_share_jav": float((m.pipe.predict(cm["text"].fillna("")) == "jav").mean())}
        log_results(TASK, "A5", m.name, "jav+ind", f"identifikasi_bahasa|adapt={n}", res)
        print(f"+{n:<5} " + "  ".join(f"{k} {v:.4f}" for k, v in res.items()))
        rows.append(res)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(sizes))
    lines = [("nusawrites_macro_f1", "NusaWrites test (macro-F1)"), ("accuracy", "tweet, semua"),
             ("acc_jav", "tweet, label jav"), ("acc_ind", "tweet, label ind")]
    for k, (key, lab) in enumerate(lines):
        y = [r[key] for r in rows]
        ax.plot(x, y, color=SERIES[k], linewidth=2, marker="o", markersize=5, label=lab)
        ax.annotate(f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_xticks(x, [f"+{n:,}".replace(",", ".") for n in sizes])
    ax.set_xlim(-0.2, len(sizes) - 0.6)
    ax.set_ylim(0.7, 1.0)
    ax.set_xlabel("tweet identifikasi_bahasa yang ditambahkan ke data latih", fontsize=9, color=MUTED)
    ax.set_ylabel("skor", fontsize=9, color=MUTED)
    n_rest = f"{len(rest):,}".replace(",", ".")
    ax.set_title(f"LinearSVC, diuji di {n_rest} tweet yang tidak dilatih (accuracy)", fontsize=10, color=INK, loc="left")
    _style(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "task1_adaptation.png", dpi=200, facecolor="white")
    print("-> results/task1_adaptation.png")


def a6() -> None:
    df = get_set("codemix-full")
    conf_t = _thresholds().get("confidence")
    print(f"code_mixed_jv_id: {len(df)} sentences")
    table = {}
    for model in trained_models():
        p = probs_for(model, "codemix-full")
        pred = pred_labels(p)
        dist = pd.Series(pred).value_counts(normalize=True)
        res = {"share_jav": dist.get("jav", 0.0), "share_ind": dist.get("ind", 0.0),
               "share_other_lang": 1 - dist.get("jav", 0.0) - dist.get("ind", 0.0),
               "mean_confidence": float(p.max(1).mean())}
        if conf_t is not None:
            res["share_below_conf_threshold"] = float((p.max(1) < conf_t).mean())
        log_results(TASK, "A6", model, "all", "code_mixed_jv_id", res)
        for lang, v in dist.items():
            log_results(TASK, "A6", model, lang, "code_mixed_jv_id", {"share": v})
        table[model] = dist
        print(f"{model:<22} " + "  ".join(f"{k} {v:.3f}" for k, v in res.items()))
    print("\nprediction distribution\n" + pd.DataFrame(table).fillna(0).round(3).to_string())
    _a6_mixed(df)


def _a6_mixed(df: pd.DataFrame) -> None:
    """is_mixed and mix_ratio from predict.py on the same 977 sentences."""
    from src.task1_lid.predict import predict
    out = [predict(t) for t in df["text"] if str(t).strip()]
    mixed = np.mean([r["is_mixed"] for r in out])
    ratio = pd.DataFrame([r["mix_ratio"] for r in out]).mean()
    log_results(TASK, "A6", "predict.py", "all", "code_mixed_jv_id",
                {"share_is_mixed": mixed, **{f"mean_ratio_{k}": v for k, v in ratio.items()}})
    print(f"\npredict.py on code-mix: is_mixed {mixed:.3f}, mean mix_ratio {ratio.round(3).to_dict()}")


def a9() -> None:
    from src.data.clean import LEVELS
    for model in trained_models():
        for lv in LEVELS:
            df, p = get_set(f"idb-{lv}"), probs_for(model, f"idb-{lv}")
            r_idb = _ood_scores(df, p)
            cm, pc = get_set(f"codemix-{lv}"), probs_for(model, f"codemix-{lv}")
            pred = pred_labels(pc)
            r_cm = {"share_jav": float((pred == "jav").mean()), "share_jav_or_ind": float(np.isin(pred, ["jav", "ind"]).mean()),
                    "mean_confidence": float(pc.max(1).mean())}
            changed = lambda key: float((get_set(f"{key}-{lv}")["text"].str.split().str.join(" ").values
                                         != get_set(f"{key}-raw")["text"].str.split().str.join(" ").values).mean())
            log_results(TASK, "A9", model, "jav+ind", f"identifikasi_bahasa|clean={lv}",
                        {**{k: r_idb[k] for k in ("accuracy", "macro_f1", "share_other_lang")},
                         "share_text_changed": changed("idb")})
            log_results(TASK, "A9", model, "all", f"code_mixed_jv_id|clean={lv}",
                        {**r_cm, "share_text_changed": changed("codemix")})
            print(f"{model:<22} {lv:<9} idb acc {r_idb['accuracy']:.4f} (changed {changed('idb'):.1%}) | codemix jav "
                  f"{r_cm['share_jav']:.3f} jav/ind {r_cm['share_jav_or_ind']:.3f} conf {r_cm['mean_confidence']:.3f} "
                  f"(changed {changed('codemix'):.1%})")


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> tuple[float, list]:
    conf, correct = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    out, rel = 0.0, []
    for lo, hi in zip(edges, edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
            rel.append((conf[m].mean(), correct[m].mean(), int(m.sum())))
    return float(out), rel


def uncalibrated(p: np.ndarray, t: float) -> np.ndarray:
    """softmax(z) from softmax(z / T): z / T = log p + const."""
    return softmax(t * np.log(np.clip(p, 1e-6, 1)), 1.0)


def _thresholds() -> dict:
    return json.loads(THRESHOLDS.read_text(encoding="utf-8")) if THRESHOLDS.exists() else {}


def confidence_threshold(p: np.ndarray, y: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Flag a prediction when confidence < t. Pick t that best separates wrong from right
    predictions (F1 of 'flagged' vs 'wrong'), on valid."""
    conf, wrong = p.max(1), p.argmax(1) != y
    rows = []
    for t in np.round(np.arange(0.3, 0.96, 0.05), 2):
        flag = conf < t
        tp = (flag & wrong).sum()
        prec = tp / flag.sum() if flag.sum() else 0.0
        rec = tp / wrong.sum() if wrong.sum() else 0.0
        rows.append({"t": t, "flagged": flag.mean(), "acc_kept": (~wrong[~flag]).mean(),
                     "acc_flagged": (~wrong[flag]).mean() if flag.any() else np.nan,
                     "error_recall": rec, "error_precision": prec,
                     "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0})
    t = pd.DataFrame(rows)
    return float(t.loc[t.f1.idxmax(), "t"]), t


def mix_threshold() -> tuple[float, pd.DataFrame, dict]:
    """Pick the is_mixed cut-off on synthetic valid with the token model predict.py uses.
    Gold 'mixed' = the sentence has both jav and ind gold tokens."""
    from src.task1_lid.predict import token_model
    from src.task1_lid.train_token import as_sents
    from src.task1_lid.build_token_dataset import ANNOTATED, SYN

    def dominant(sents_labels):
        out = []
        for labs in sents_labels:
            j, i = labs.count("jav"), labs.count("ind")
            out.append(max(j, i) / (j + i) if j + i >= 2 else 1.0)
        return np.array(out)

    def load(split):
        if ANNOTATED.exists() and split.startswith("real"):
            real = pd.read_csv(ANNOTATED, keep_default_na=False)
            return as_sents(real[real.split == split.split("-")[1]])
        return as_sents(pd.read_csv(SYN / f"synthetic-{split.split('-')[1]}.csv", keep_default_na=False))

    tm = token_model()
    tune = "real-valid" if ANNOTATED.exists() else "synthetic-valid"
    report = {}
    grid = np.round(np.r_[np.arange(0.55, 1.0, 0.05), 0.975, 0.99], 3)
    tables = {}
    has_real_test = ANNOTATED.exists() and (pd.read_csv(ANNOTATED).split == "test").any()
    for split in dict.fromkeys([tune, "synthetic-test"] + (["real-test"] if has_real_test else [])):
        _, toks, gold = load(split)
        gold_mixed = np.array([("jav" in g and "ind" in g) for g in gold])
        dom = dominant(tm.predict(toks))
        rows = []
        for t in grid:
            pm = dom < t
            tp = (pm & gold_mixed).sum()
            prec, rec = (tp / pm.sum() if pm.sum() else 0.0), (tp / gold_mixed.sum() if gold_mixed.sum() else 0.0)
            rows.append({"t": t, "pred_mixed": pm.mean(), "precision": prec, "recall": rec,
                         "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                         "accuracy": (pm == gold_mixed).mean()})
        tables[split] = pd.DataFrame(rows)
        report[split] = {"sentences": len(gold), "gold_mixed": float(gold_mixed.mean())}
    best = float(tables[tune].loc[tables[tune].f1.idxmax(), "t"])
    for split, tb in tables.items():
        report[split].update(tb[tb.t == best].iloc[0].drop("t").round(4).to_dict())
    return best, tables[tune], {"tuned_on": tune, **report}


def a8() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid, test = get_set("valid"), get_set("test")
    yv = np.array([LABELS.index(l) for l in valid["label"]])
    yt = np.array([LABELS.index(l) for l in test["label"]])
    models = trained_models()
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    print(f"{'model':<22}{'T':>7}{'ECE raw':>9}{'ECE cal':>9}  (test, 15 bins)")
    for k, (model, ax) in enumerate(zip(models, axes)):
        t = temperature_of(model)
        pt = probs_for(model, "test")
        raw = uncalibrated(pt, t)
        e_raw, rel_raw = ece(raw, yt)
        e_cal, rel_cal = ece(pt, yt)
        e_val, _ = ece(probs_for(model, "valid"), yv)
        idb = get_set("idb-full")
        res = {"ece_raw": e_raw, "ece_calibrated": e_cal, "ece_valid_calibrated": e_val, "temperature": t,
               "ece_idb_calibrated": ece(probs_for(model, "idb-full"), np.array([LABELS.index(l) for l in idb.label]))[0]}
        log_results(TASK, "A8", model, "all", "test", res)
        print(f"{model:<22}{t:>7.3f}{e_raw:>9.4f}{e_cal:>9.4f}   valid {e_val:.4f}  identifikasi {res['ece_idb_calibrated']:.4f}")

        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        for rel, style, lab in ((rel_raw, (0, (1, 1.5)), f"T=1  ECE {e_raw:.3f}"), (rel_cal, "-", f"T={t:.2f}  ECE {e_cal:.3f}")):
            c, a, _ = zip(*rel)
            ax.plot(c, a, color=SERIES[k], linewidth=2, linestyle=style, marker="o", markersize=4, label=lab)
        ax.set_title(NICE.get(model, model), fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("confidence", fontsize=9, color=MUTED)
        _style(ax)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right", labelcolor=INK)
    axes[0].set_ylabel("accuracy", fontsize=9, color=MUTED)
    fig.suptitle("Reliability on NusaWrites test (dotted: raw scores, solid: temperature-scaled)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "task1_calibration.png", dpi=200, facecolor="white")
    print("-> results/task1_calibration.png")

    best = best_model()
    conf_t, table = confidence_threshold(probs_for(best, "valid"), yv)
    print(f"\nconfidence threshold for {best} (valid):\n" + table.round(4).to_string(index=False))
    checks = {}
    for key in ("test", "idb-full", "codemix-full"):
        p = probs_for(best, key)
        flag = p.max(1) < conf_t
        df = get_set(key)
        y = np.array([LABELS.index(l) for l in df.label])
        checks[key] = {"flagged": round(float(flag.mean()), 4),
                       "acc_kept": round(float((p.argmax(1) == y)[~flag].mean()), 4),
                       "acc_flagged": round(float((p.argmax(1) == y)[flag].mean()), 4) if flag.any() else None}
    print(f"chosen confidence threshold {conf_t}: " + json.dumps(checks))

    mix_t, mtable, mreport = mix_threshold()
    print(f"\nis_mixed threshold ({mreport['tuned_on']}):\n" + mtable.round(4).to_string(index=False))
    print(f"chosen is_mixed threshold {mix_t}: " + json.dumps(mreport))

    out = {"confidence": conf_t, "confidence_model": best, "confidence_checks": checks,
           "is_mixed": mix_t, "is_mixed_token_model": _token_model_name(), "is_mixed_report": mreport}
    THRESHOLDS.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    log_results(TASK, "A8", best, "all", "thresholds", {"confidence_threshold": conf_t, "is_mixed_threshold": mix_t})
    print(f"-> {THRESHOLDS.relative_to(RESULTS.parent)}")


def _token_model_name() -> str:
    from src.task1_lid.tokens import TOKEN_MODELS_DIR
    p = TOKEN_MODELS_DIR / "best.json"
    return json.loads(p.read_text())["name"] if p.exists() else "lexicon-nusax+corpus"


def errors() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    model = best_model()
    test = get_set("test")
    p = probs_for(model, "test")
    pred = pred_labels(p)
    y = test["label"].values

    cm = confusion_matrix(y, pred, labels=LABELS)
    norm = cm / cm.sum(1, keepdims=True)
    blues = LinearSegmentedColormap.from_list("ramp", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.imshow(norm, cmap=blues, vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(LABELS)), LABELS, fontsize=9, color=INK)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=9, color=INK)
    ax.set_xlabel("predicted", color=MUTED)
    ax.set_ylabel("true", color=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    acc, mf1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    ax.set_title(f"{NICE.get(model, model)} on NusaWrites test (n={len(y):,}), acc {acc:.3f}, macro-F1 {mf1:.3f}\n"
                 "cell = count, shade = share of the true class", fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "task1_confusion_matrix.png", dpi=200, facecolor="white")
    print(f"-> results/task1_confusion_matrix.png ({model})")

    pairs = Counter(frozenset((a, b)) for a, b in zip(y, pred) if a != b)
    directed = Counter((a, b) for a, b in zip(y, pred) if a != b)
    top = [(tuple(sorted(k)), v) for k, v in pairs.most_common(8)]
    print("\nmost confused pairs (both directions):")
    for (a, b), v in top:
        print(f"  {a}-{b}: {v}  ({a}->{b} {directed[(a, b)]}, {b}->{a} {directed[(b, a)]})")
    pd.DataFrame([{"pair": f"{a}-{b}", "errors": v, f"a_to_b": directed[(a, b)], "b_to_a": directed[(b, a)]}
                  for (a, b), v in top]).to_csv(RESULTS / "task1_confused_pairs.csv", index=False)

    conf = p.max(1)
    ex = []
    (a, b), _ = top[0]
    for src, dst in ((a, b), (b, a)):
        m = (y == src) & (pred == dst)
        for i in np.where(m)[0][np.argsort(-conf[m])][:3]:
            ex.append({"kind": f"confused {src}->{dst}", "id": test.id.iloc[i], "text": test.text.iloc[i],
                       "label": src, "pred": dst, "confidence": round(float(conf[i]), 3)})

    nwords = np.array([len(str(t).split()) for t in test.text])
    wrong = y != pred
    short = wrong & (nwords < 5)
    share_short = short.sum() / wrong.sum()
    print(f"\nerrors: {wrong.sum()} of {len(y)}; under 5 words: {short.sum()} ({share_short:.1%} of errors, "
          f"short sentences are {np.mean(nwords < 5):.1%} of test, error rate {wrong[nwords < 5].mean():.1%} vs "
          f"{wrong[nwords >= 5].mean():.1%})")
    for i in np.where(short)[0][:8]:
        ex.append({"kind": "short sentence", "id": test.id.iloc[i], "text": test.text.iloc[i],
                   "label": y[i], "pred": pred[i], "confidence": round(float(conf[i]), 3)})
    log_results(TASK, "ERR", model, "all", "test", {"errors": int(wrong.sum()), "errors_under5": int(short.sum()),
                                                    "share_errors_under5": share_short})

    cmx = get_set("codemix-full")
    pc = probs_for(model, "codemix-full")
    as_ind = np.where(pred_labels(pc) == "ind")[0]
    as_ind = as_ind[np.argsort(-pc[as_ind].max(1))]
    print(f"\ncode-mix sentences (labelled Javanese) predicted ind: {len(as_ind)} of {len(cmx)}; most confident:")
    for i in as_ind[:8]:
        print(f"  {pc[i].max():.3f}  {cmx.text.iloc[i]}")
        ex.append({"kind": "codemix predicted ind", "id": cmx.id.iloc[i], "text": cmx.text.iloc[i],
                   "label": "jav", "pred": "ind", "confidence": round(float(pc[i].max()), 3)})
    pd.DataFrame(ex).to_csv(RESULTS / "task1_error_examples.csv", index=False)
    print("-> results/task1_error_examples.csv")
    _ambiguity()


def _ambiguity() -> None:
    """4.6 point 4: sentences identical across NusaWrites languages."""
    frames = []
    for lang in NUSAWRITES_LANGS:
        for s in ("train", "valid", "test"):
            df = pd.read_csv(PROCESSED / "mt" / f"{lang}-{s}.csv")
            frames.append(df.assign(lang=lang))
    mt = pd.concat(frames, ignore_index=True)
    norm = lambda s: s.fillna("").str.lower().str.split().str.join(" ")
    mt["t"], mt["i"] = norm(mt.tgt_text), norm(mt.ind_text)
    local = mt[["t", "lang"]].drop_duplicates()
    multi = local.groupby("t").lang.nunique()
    n_multi = int((multi > 1).sum())
    ind_set = set(mt.i)
    same_as_ind = mt.t.isin(ind_set)
    copy = (mt.t == mt.i)
    print(f"\nNusaWrites: {local.t.nunique()} distinct local sentences, {n_multi} appear in more than one language "
          f"({n_multi / local.t.nunique():.2%}); {int(same_as_ind.sum())} of {len(mt)} local sentences "
          f"({same_as_ind.mean():.2%}) are word-for-word identical to some Indonesian sentence, "
          f"{int(copy.sum())} to their own translation")
    per_lang = mt.assign(copy=copy).groupby("lang").copy.mean().sort_values(ascending=False)
    print("share of local sentences identical to their own Indonesian side:\n" + per_lang.round(4).to_string())
    log_results(TASK, "ERR", "data", "all", "nusawrites-ambiguity",
                {"local_sentences": local.t.nunique(), "in_multiple_langs": n_multi,
                 "identical_to_any_ind": int(same_as_ind.sum()), "identical_to_own_ind": int(copy.sum())})
    for lang, v in per_lang.items():
        log_results(TASK, "ERR", "data", lang, "nusawrites-ambiguity", {"share_identical_to_own_ind": v})


def main() -> None:
    steps = {"a2": a2, "a3": a3, "a4": a4, "a5": a5, "a5b": a5b, "a6": a6, "a8": a8, "a9": a9, "errors": errors}
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=list(steps) + ["all"])
    step = ap.parse_args().step
    # a8 first: a6 uses its confidence threshold
    for name in (["a8", "a2", "a3", "a4", "a5", "a5b", "a6", "a9", "errors"] if step == "all" else [step]):
        print(f"\n===== {name} =====")
        steps[name]()


if __name__ == "__main__":
    main()
