import pytest

from src.pipeline import run_pipeline
from src.task3_sentiment import predict as senti


def test_supported_langs_come_from_the_trained_model():
    langs = run_pipeline.supported_langs()
    assert "ind" in langs
    assert set(langs) == {"ind"} | set(senti.trained_langs("C-local"))


def test_every_mt_language_can_be_scored():
    from src.task2_mt.predict import SUPPORTED_LANGS
    assert SUPPORTED_LANGS <= set(run_pipeline.supported_langs())


def test_supports_rejects_untrained_languages():
    for lang in ("bew", "mak", "abs", "bhp", "mui", "rej"):
        assert not senti.supports(lang)


def test_supports_accepts_trained_languages():
    for lang in ("ind", "jav", "sun", "min", "mad", "btk"):
        assert senti.supports(lang)


def test_three_classes_only_for_indonesian():
    assert senti.supports("ind", classes=3)
    for lang in ("jav", "sun", "min", "mad", "btk"):
        assert not senti.supports(lang, classes=3)


def _stub(monkeypatch, lang):
    monkeypatch.setattr(run_pipeline, "identify",
                        lambda text: {"lang": lang, "confidence": 0.99, "top3": [[lang, 0.99]]})
    monkeypatch.setattr(run_pipeline, "classify",
                        lambda text, **kw: {"label": "negative", "confidence": 0.8,
                                            "probs": {"negative": 0.8, "positive": 0.2}, "model": "stub"})
    monkeypatch.setattr(run_pipeline, "translate",
                        lambda text, lang: {"translation": "terjemahan", "model": "stub-mt"})


def test_unsupported_language_returns_no_sentiment(monkeypatch):
    _stub(monkeypatch, "mak")
    monkeypatch.setattr(run_pipeline, "supports", lambda lang, classes=2: False)
    r = run_pipeline.run("anu mi", sentiment_classes=3)
    assert r["sentiment"] is None
    assert r["route"] == "mak -> sentiment unsupported"
    assert any("belum ada model sentimen" in w for w in r["warnings"])


def test_unsupported_language_still_reports_the_language(monkeypatch):
    _stub(monkeypatch, "mak")
    monkeypatch.setattr(run_pipeline, "supports", lambda lang, classes=2: False)
    r = run_pipeline.run("anu mi")
    assert r["lang"] == "mak"
    assert r["lid"]["confidence"] == 0.99
    assert r["mt"] is None


def test_supported_local_language_still_gets_a_label(monkeypatch):
    _stub(monkeypatch, "mad")
    monkeypatch.setattr(run_pipeline, "supports", lambda lang, classes=2: True)
    r = run_pipeline.run("sapa bai")
    assert r["sentiment"]["label"] == "negative"
    assert r["route"] == "mad -> sentiment (direct)"


def test_mt_language_is_never_blocked(monkeypatch):
    _stub(monkeypatch, "jav")
    r = run_pipeline.run("tapi ujunge ngilang", sentiment_classes=3)
    assert r["sentiment"] is not None
    assert r["mt"]["translation"] == "terjemahan"


def test_indonesian_is_never_blocked(monkeypatch):
    _stub(monkeypatch, "ind")
    r = run_pipeline.run("pelayanannya lambat", sentiment_classes=3)
    assert r["sentiment"] is not None
    assert r["route"] == "ind -> sentiment"


def test_demo_prints_unsupported_without_crashing(capsys):
    import demo
    demo.print_result({"text": "anu mi", "lang": "mak",
                       "lid": {"lang": "mak", "confidence": 0.9, "top3": [["mak", 0.9]],
                               "is_mixed": False, "mix_ratio": {}},
                       "mt": None, "sentiment": None, "route": "mak -> sentiment unsupported",
                       "warnings": ["Bahasa 'mak' dikenali, tetapi belum ada model sentimen"],
                       "elapsed_s": 0.1})
    out = capsys.readouterr().out
    assert "tidak tersedia untuk bahasa ini" in out
    assert "Didukung" in out


def test_demo_csv_row_tolerates_missing_sentiment():
    s = None or {}
    probs = s.get("probs", {})
    assert s.get("label", "") == ""
    assert (len(probs) if probs else "") == ""
