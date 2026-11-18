import numpy as np
import pytest

from src.task1_lid.build_token_dataset import _splice
from src.task1_lid.sentence import LABELS, fit_temperature, softmax
from src.task1_lid.tokens import rule_other, switch_points, token_metrics, tokenize


def test_tokenize_drops_punctuation_keeps_symbols():
    assert tokenize("Kini tinggal aku sendiri.... ⏭") == ["Kini", "tinggal", "aku", "sendiri", "⏭"]
    assert tokenize("ngono-ngono :) @admin #solo") == ["ngono-ngono", ":)", "@admin", "#solo"]


def test_rule_other():
    for t in ["600", "15", "@admin", "#solo", ":)", "wkwkwk", "Haha", "https://x.id/a", "⏭"]:
        assert rule_other(t), t
    for t in ["aku", "wae", "tapi", "Kuat", "haus", "kw", "ak"]:
        assert not rule_other(t), t


def test_switch_points_skip_other():
    assert switch_points(["jav", "other", "ind", "ind", "jav"]) == [False, False, True, False, True]


def test_token_metrics_perfect_and_majority():
    gold = [["jav", "jav", "ind", "other"]]
    assert token_metrics(gold, gold)["switch_f1"] == 1.0
    majority = token_metrics(gold, [["jav", "jav", "jav", "jav"]])
    assert majority["accuracy"] == 0.5 and majority["switch_f1"] == 0.0


def test_splice_keeps_token_origin():
    import random
    ind, jav = ["saya", "tidak", "tahu", "itu"], ["aku", "ora", "ngerti", "kuwi"]
    for seed in range(30):
        toks, labs = _splice(ind, jav, random.Random(seed))
        assert len(toks) == len(labs) > 0
        for t, l in zip(toks, labs):
            assert t in (ind if l == "ind" else jav)


def test_temperature_scaling_softens_overconfident_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, len(LABELS), 500)
    scores = rng.normal(size=(500, len(LABELS)))
    scores[np.arange(500), y] += 1.0
    t = fit_temperature(scores * 10, y)
    assert t > 1
    assert softmax(scores * 10, t).max(1).mean() < softmax(scores * 10).max(1).mean()


def test_predict_contract():
    from src.task1_lid import predict as mod
    try:
        r = mod.predict("tapi ujunge ngilang yo podo wae min")
    except FileNotFoundError:
        pytest.skip("models/task1 not trained on this machine")
    assert set(r) == {"lang", "confidence", "top3", "is_mixed", "token_langs", "mix_ratio"}
    assert r["lang"] in mod.LANGS and r["lang"] == r["top3"][0][0]
    assert 0 <= r["confidence"] <= 1 and len(r["top3"]) == 3
    assert isinstance(r["is_mixed"], bool)
    assert [t for t, _ in r["token_langs"]] == ["tapi", "ujunge", "ngilang", "yo", "podo", "wae", "min"]
    assert set(r["mix_ratio"]) == {"jav", "ind", "other"}
    assert not mod.IS_STUB
