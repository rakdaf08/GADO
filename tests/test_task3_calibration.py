import json

import numpy as np
import pytest

from src.common.calibration import brier, ece, fit_temperature, nll, softmax


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0], [-5.0, 0.0, 5.0]]))
    assert np.allclose(p.sum(1), 1.0)
    assert (p > 0).all()


def test_softmax_is_shift_invariant():
    z = np.array([[1.0, 2.0, 3.0]])
    assert np.allclose(softmax(z), softmax(z - 7.3))


def test_higher_temperature_flattens():
    z = np.array([[0.0, 6.0]])
    assert softmax(z, 1.0).max() > softmax(z, 3.0).max() > softmax(z, 10.0).max()


def test_temperature_does_not_change_argmax():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(200, 3)) * 4
    for t in (0.5, 1.0, 2.0, 7.0):
        assert (softmax(z, t).argmax(1) == z.argmax(1)).all()


def test_fit_temperature_recovers_known_scaling():
    """Logit yang sengaja dilebarkan 4x harus menghasilkan suhu dekat 4."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 3))
    y = np.array([rng.choice(3, p=p) for p in softmax(z)])
    assert fit_temperature(z * 4, y) == pytest.approx(4.0, rel=0.15)


def test_fit_temperature_near_one_when_already_calibrated():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(4000, 3)) * 2
    y = np.array([rng.choice(3, p=p) for p in softmax(z)])
    assert fit_temperature(z, y) == pytest.approx(1.0, abs=0.2)


def test_fitting_lowers_nll_on_overconfident_scores():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(2000, 2))
    y = np.array([rng.choice(2, p=p) for p in softmax(z)])
    over = z * 6
    t = fit_temperature(over, y)
    assert nll(softmax(over, t), y) < nll(softmax(over, 1.0), y)
    assert ece(softmax(over, t), y)[0] < ece(softmax(over, 1.0), y)[0]


def test_ece_zero_for_perfectly_calibrated_certainty():
    p = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    y = np.array([0, 1, 0])
    assert ece(p, y)[0] == pytest.approx(0.0, abs=1e-9)


def test_ece_large_when_confident_and_wrong():
    p = np.array([[0.99, 0.01]] * 50)
    y = np.array([1] * 50)
    assert ece(p, y)[0] > 0.9


def test_ece_bins_report_counts():
    rng = np.random.default_rng(3)
    p = softmax(rng.normal(size=(300, 3)))
    y = rng.integers(0, 3, size=300)
    total, rel = ece(p, y)
    assert 0 <= total <= 1
    assert sum(r[2] for r in rel) == 300


def test_brier_and_nll_reward_truth():
    good = np.array([[0.9, 0.1]])
    bad = np.array([[0.1, 0.9]])
    y = np.array([0])
    assert brier(good, y) < brier(bad, y)
    assert nll(good, y) < nll(bad, y)


def test_temperatures_file_shape_if_present():
    from src.task3_sentiment.predict import TEMPERATURES, temperature_of
    if not TEMPERATURES.is_file():
        pytest.skip("models not calibrated yet")
    payload = json.loads(TEMPERATURES.read_text(encoding="utf-8"))
    assert payload["models"]
    for name, info in payload["models"].items():
        assert info["temperature"] > 0
        assert temperature_of(name) == pytest.approx(info["temperature"])
        assert all(m["accuracy_unchanged"] for m in info["test"].values())
        if info["applied"]:
            assert info["temperature"] == pytest.approx(info["fitted_temperature"])
            assert info["valid_ece_calibrated"] < info["valid_ece_raw"]
        else:
            assert info["temperature"] == 1.0
            assert info["valid_ece_calibrated"] == pytest.approx(info["valid_ece_raw"])


def test_calibration_never_moves_the_predicted_label():
    """Pengaman utama: suhu hanya mengubah angka keyakinan, bukan jawaban model."""
    rng = np.random.default_rng(7)
    z = rng.normal(size=(500, 3)) * 3
    base = softmax(z, 1.0).argmax(1)
    for t in (0.74, 1.0, 1.07, 2.15, 3.22):
        assert (softmax(z, t).argmax(1) == base).all()


def test_unknown_model_falls_back_to_one():
    from src.task3_sentiment.predict import temperature_of
    assert temperature_of("model-yang-tidak-ada") == 1.0
