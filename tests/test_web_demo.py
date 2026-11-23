import pytest

import web_demo


@pytest.fixture
def client():
    app = web_demo.create_app()
    app.config.update(TESTING=True)
    return app.test_client()


@pytest.fixture
def result():
    return {
        "text": "Aku seneng banget.", "lang": "jav",
        "lid": {"lang": "jav", "confidence": 0.9, "top3": [["jav", 0.9], ["ind", 0.07], ["sun", 0.03]],
                "is_mixed": False, "token_langs": [["Aku", "jav"]], "mix_ratio": {"jav": 1, "ind": 0, "other": 0}},
        "mt": {"translation": "Aku senang sekali.", "model": "indobart-v2-indobart-multi"},
        "sentiment": {"label": "neutral", "confidence": 0.9, "probs": {"negative": 0.05, "neutral": 0.9, "positive": 0.05}, "model": "nx-nusabert-ind-ep20-lr5e-05"},
        "route": "jav -> MT -> sentiment", "warnings": [], "elapsed_s": 1.2,
    }


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b'lang="id"' in response.data
    assert b'maxlength="2000"' in response.data
    assert b'Proses teks' in response.data


@pytest.mark.parametrize("payload", [None, [], True, {}, {"text": None}, {"text": 4}, {"text": ""}, {"text": "  \n"}, {"text": "a" * 2001}])
def test_invalid_input_does_not_call_model(client, monkeypatch, payload):
    def unexpected(text, classes=3):
        pytest.fail("Invalid input reached the pipeline")
    monkeypatch.setattr(web_demo, "analyze_text", unexpected)
    response = client.post("/api/analyze", json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"]


def test_invalid_json(client):
    response = client.post("/api/analyze", data='{"text":', content_type="application/json")
    assert response.status_code == 400
    assert response.is_json


def test_request_limit(client):
    response = client.post("/api/analyze", json={"text": "a" * 40000})
    assert response.status_code == 413
    assert response.is_json


def test_pipeline_response_preserves_contract(client, monkeypatch, result):
    received = []
    def fake_run(text, classes=3):
        received.append((text, classes))
        return result
    monkeypatch.setattr(web_demo, "analyze_text", fake_run)
    response = client.post("/api/analyze", json={"text": "  Aku seneng banget.  "})
    assert response.status_code == 200
    assert response.get_json() == result
    assert received == [("Aku seneng banget.", 3)]


@pytest.mark.parametrize("lang", ["ind", "mad"])
def test_skipped_translation_and_warnings(client, monkeypatch, result, lang):
    result.update(lang=lang, mt=None, route=f"{lang} -> sentiment", warnings=["Direct classification"])
    if lang == "mad":
        result["sentiment"] = {"label": "positive", "confidence": 0.8, "probs": {"negative": 0.2, "positive": 0.8}, "model": "multi5-nusabert"}
    monkeypatch.setattr(web_demo, "analyze_text", lambda text, classes=3: result)
    data = client.post("/api/analyze", json={"text": "Contoh"}).get_json()
    assert data["mt"] is None
    assert data["warnings"] == ["Direct classification"]


@pytest.mark.parametrize("classes", [2, 3])
def test_analyze_text_passes_the_class_count(monkeypatch, result, classes):
    from src.pipeline import run_pipeline

    received = []
    def fake_run(text, **kwargs):
        received.append((text, kwargs))
        return result
    monkeypatch.setattr(run_pipeline, "run", fake_run)
    assert web_demo.analyze_text("Contoh", classes) == result
    assert received == [("Contoh", {"sentiment_classes": classes})]


def test_analyze_text_defaults_to_three_classes(monkeypatch, result):
    from src.pipeline import run_pipeline

    received = []
    monkeypatch.setattr(run_pipeline, "run", lambda text, **kw: received.append(kw) or result)
    web_demo.analyze_text("Contoh")
    assert received == [{"sentiment_classes": 3}]


@pytest.mark.parametrize("classes", [2, 3])
def test_api_forwards_the_requested_class_count(client, monkeypatch, result, classes):
    received = []
    monkeypatch.setattr(web_demo, "analyze_text", lambda text, c=3: received.append(c) or result)
    response = client.post("/api/analyze", json={"text": "Contoh", "classes": classes})
    assert response.status_code == 200
    assert received == [classes]


def test_api_defaults_to_three_classes(client, monkeypatch, result):
    received = []
    monkeypatch.setattr(web_demo, "analyze_text", lambda text, c=3: received.append(c) or result)
    client.post("/api/analyze", json={"text": "Contoh"})
    assert received == [3]


@pytest.mark.parametrize("classes", [1, 4, 0, -1, "3", 3.5, None, [3]])
def test_api_rejects_an_invalid_class_count(client, monkeypatch, classes):
    def unexpected(text, classes=3):
        pytest.fail("Invalid class count reached the pipeline")
    monkeypatch.setattr(web_demo, "analyze_text", unexpected)
    response = client.post("/api/analyze", json={"text": "Contoh", "classes": classes})
    assert response.status_code == 400
    assert "2 atau 3" in response.get_json()["error"]


def test_page_offers_both_class_modes(client):
    html = client.get("/").data.decode("utf-8")
    assert 'name="classes" value="3" checked' in html
    assert 'name="classes" value="2"' in html


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("lang", ["ind", "jav", "sun", "min", "mad"])
def test_pipeline_sentiment_routes(monkeypatch, classes, lang):
    from src.pipeline import run_pipeline

    calls = []
    def fake_classify(text, lang="ind", classes=2):
        calls.append((text, lang, classes))
        return {"label": "neutral" if classes == 3 else "positive"}
    monkeypatch.setattr(run_pipeline, "classify", fake_classify)
    monkeypatch.setattr(run_pipeline, "translate", lambda text, lang: {"translation": "Teks Indonesia", "model": "MT"})
    monkeypatch.setattr(run_pipeline, "identify", lambda text: {"lang": lang, "confidence": 0.99})
    result = run_pipeline.run("Teks asli", sentiment_classes=classes)
    translated = lang in {"jav", "sun", "min"}
    expected_classes = 2 if lang == "mad" else classes
    assert calls == [("Teks Indonesia" if translated else "Teks asli", "mad" if lang == "mad" else "ind", expected_classes)]
    assert (result["mt"] is not None) == translated
    assert any("netral belum tersedia" in w for w in result["warnings"]) == (lang == "mad" and classes == 3)


def test_pipeline_default_remains_binary(monkeypatch):
    from src.pipeline import run_pipeline

    calls = []
    monkeypatch.setattr(run_pipeline, "classify", lambda text, **kwargs: calls.append(kwargs) or {})
    run_pipeline.run("Contoh", lang="ind")
    assert calls == [{"lang": "ind", "classes": 2}]


@pytest.mark.parametrize("error", [FileNotFoundError("missing"), OSError("invalid model")])
def test_unavailable_model(client, monkeypatch, error):
    def fail(text, classes=3):
        raise error
    monkeypatch.setattr(web_demo, "analyze_text", fail)
    response = client.post("/api/analyze", json={"text": "Contoh"})
    assert response.status_code == 503
    assert "Model belum siap" in response.get_json()["error"]
    assert "sentiment" not in response.get_json()


def test_unexpected_error_returns_json(client, monkeypatch):
    def fail(text, classes=3):
        raise RuntimeError("Internal failure details")
    monkeypatch.setattr(web_demo, "analyze_text", fail)
    response = client.post("/api/analyze", json={"text": "Contoh"})
    assert response.status_code == 500
    assert "Internal failure details" not in response.get_json()["error"]


def test_inference_is_serialized(monkeypatch, result):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock
    from time import sleep

    app = web_demo.create_app()
    barrier, guard = Barrier(2), Lock()
    active = peak = 0

    def fake_run(text, classes=3):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        sleep(0.05)
        with guard:
            active -= 1
        return result

    def send():
        with app.test_client() as client:
            barrier.wait(timeout=5)
            return client.post("/api/analyze", json={"text": "Contoh"}).status_code

    monkeypatch.setattr(web_demo, "analyze_text", fake_run)
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _: send(), range(2)))
    assert responses == [200, 200]
    assert peak == 1
