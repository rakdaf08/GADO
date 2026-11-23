import pytest

from src.task2_mt.predict import beam_width

SETTINGS = {"beam": 5}


def test_defaults_to_the_trained_beam(monkeypatch):
    monkeypatch.delenv("GADO_MT_BEAM", raising=False)
    assert beam_width(SETTINGS) == 5


@pytest.mark.parametrize("raw,expected", [("1", 1), ("3", 3), ("5", 5), ("  2 ", 2)])
def test_env_overrides_the_trained_beam(monkeypatch, raw, expected):
    monkeypatch.setenv("GADO_MT_BEAM", raw)
    assert beam_width(SETTINGS) == expected


@pytest.mark.parametrize("raw", ["0", "-1", "-5"])
def test_rejects_a_beam_below_one(monkeypatch, raw):
    monkeypatch.setenv("GADO_MT_BEAM", raw)
    with pytest.raises(ValueError, match="at least 1"):
        beam_width(SETTINGS)


@pytest.mark.parametrize("raw", ["", "lima", "2.5", "1,5"])
def test_rejects_a_beam_that_is_not_an_integer(monkeypatch, raw):
    monkeypatch.setenv("GADO_MT_BEAM", raw)
    with pytest.raises(ValueError, match="positive integer"):
        beam_width(SETTINGS)


def test_evaluation_does_not_read_the_env(monkeypatch):
    """Evaluasi E1-E4 memakai beam dari run_config, bukan variabel lingkungan."""
    import inspect

    from src.pipeline import evaluate_e2e
    source = inspect.getsource(evaluate_e2e)
    assert "GADO_MT_BEAM" not in source
    assert 'beam=settings["beam"]' in source


def test_demos_keep_the_trained_beam():
    """Demo memakai beam yang sama dengan evaluasi; beam 1 hanya lewat env kalau diminta."""
    from pathlib import Path

    from src.data.config import ROOT
    for name in ("demo.py", "web_demo.py"):
        source = Path(ROOT / name).read_text(encoding="utf-8")
        assert "GADO_MT_BEAM" not in source, name
