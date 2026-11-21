import csv

import pytest

import demo


def prediction(text, lang="ind", classes=3):
    probs = {"negative": 0.05, "neutral": 0.9, "positive": 0.05} if classes == 3 else {"negative": 0.2, "positive": 0.8}
    return {
        "text": text, "lang": lang,
        "lid": {"lang": lang, "confidence": 0.95, "top3": [[lang, 0.95], ["sun", 0.03], ["min", 0.02]],
                "is_mixed": False, "mix_ratio": {"jav": 0, "ind": 1, "other": 0}},
        "mt": None,
        "sentiment": {"label": max(probs, key=probs.get), "confidence": max(probs.values()), "probs": probs, "model": "test-model"},
        "route": f"{lang} -> sentiment", "warnings": [], "elapsed_s": 0.1,
    }


@pytest.mark.parametrize("argv", [[], ["--interactive"]])
def test_interactive_accepts_multiple_inputs(monkeypatch, capsys, argv):
    inputs = iter(["  ", "Rapat dimulai.", "Kalimat berikutnya.", ":q"])
    calls = []
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    def fake_run(text, *, sentiment_classes):
        calls.append((text, sentiment_classes))
        return prediction(text)
    monkeypatch.setattr(demo, "run", fake_run)
    demo.main(argv)
    output = capsys.readouterr().out
    assert calls == [("Rapat dimulai.", 3), ("Kalimat berikutnya.", 3)]
    assert output.count("[1] Language Identification") == 2
    assert output.count("Sentiment Analysis (3 kelas)") == 2
    assert "neutral" in output


@pytest.mark.parametrize("signal", [EOFError, KeyboardInterrupt])
def test_interactive_exits_cleanly(monkeypatch, signal):
    def stop(prompt):
        raise signal
    monkeypatch.setattr("builtins.input", stop)
    demo.main([])


def test_interactive_can_interrupt_inference(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "Contoh")
    def stop(text, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(demo, "run", stop)
    demo.main([])


def test_text_defaults_to_three_classes(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(demo, "run", lambda text, **kwargs: calls.append((text, kwargs)) or prediction(text))
    demo.main(["--text", "  Rapat dimulai.  "])
    assert calls == [("Rapat dimulai.", {"sentiment_classes": 3})]
    output = capsys.readouterr().out
    assert "neutral 0.9000" in output and "Model    : test-model" in output


def test_binary_comparison(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(demo, "run", lambda text, **kwargs: calls.append(kwargs) or prediction(text, classes=2))
    monkeypatch.setattr(demo, "run_direct", lambda text, lang: {"label": "negative", "confidence": 0.7})
    demo.main(["--text", "Contoh", "--compare", "--classes", "2"])
    assert calls == [{"sentiment_classes": 2}]
    assert "Perbandingan (2 kelas)" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["--text", "  "], ["--out", "hasil.csv"], ["--compare"],
    ["--file", "contoh.txt", "--compare", "--classes", "2"],
    ["--text", "Contoh", "--file", "contoh.txt"], ["--classes", "4"],
])
def test_invalid_options_rejected(argv):
    with pytest.raises(SystemExit) as error:
        demo.main(argv)
    assert error.value.code == 2


def test_batch_keeps_class_count_and_neutral_scores(monkeypatch, tmp_path):
    source, target = tmp_path / "contoh.txt", tmp_path / "hasil.csv"
    source.write_text("Indonesia\n\nMadura\n", encoding="utf-8-sig")
    def fake_run(text, *, sentiment_classes):
        assert sentiment_classes == 3
        result = prediction(text, lang="mad" if text == "Madura" else "ind", classes=2 if text == "Madura" else 3)
        if text == "Madura":
            result["warnings"] = ["netral belum tersedia"]
        return result
    monkeypatch.setattr(demo, "run", fake_run)
    demo.main(["--file", str(source), "--out", str(target)])
    with target.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["label"] == "neutral" and rows[0]["p_neutral"] == "0.9"
    assert rows[0]["sentiment_classes"] == "3"
    assert rows[1]["sentiment_classes"] == "2" and rows[1]["p_neutral"] == ""
    assert rows[1]["warnings"] == "netral belum tersedia"


def test_empty_batch_writes_header(tmp_path, capsys):
    source = tmp_path / "empty.txt"
    source.write_text("\n", encoding="utf-8")
    demo.main(["--file", str(source)])
    assert capsys.readouterr().out.strip().split(",") == demo.CSV_FIELDS


def test_missing_model_reports_lid_only(monkeypatch, capsys):
    def fail(text, **kwargs):
        raise FileNotFoundError("No trained MT model")
    monkeypatch.setattr(demo, "run", fail)
    monkeypatch.setattr(demo.lid_mod, "predict", lambda text: prediction(text)["lid"])
    with pytest.raises(SystemExit) as error:
        demo.main(["--text", "Contoh"])
    assert error.value.code == 2
    output = capsys.readouterr().out
    assert "Bobot MT tidak ditemukan" in output
    assert "MT dan sentimen dilewati" in output
    assert "[3] Sentiment Analysis" not in output
