"""Temperature scaling dan pengukuran kalibrasi."""

import numpy as np


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray, bounds: tuple = (-5, 5)) -> float:
    """Mencari suhu T yang meminimalkan NLL softmax(logits / T) pada data kalibrasi."""
    from scipy.optimize import minimize_scalar

    def nll(log_t):
        p = softmax(logits, np.exp(log_t))
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

    return float(np.exp(minimize_scalar(nll, bounds=bounds, method="bounded").x))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> tuple[float, list]:
    """Expected calibration error beserta titik-titik reliability diagram."""
    conf, correct = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    out, rel = 0.0, []
    for lo, hi in zip(edges, edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
            rel.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return float(out), rel


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def brier(p: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((p - onehot) ** 2).sum(1).mean())
