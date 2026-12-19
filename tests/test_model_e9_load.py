"""QA: загрузка фактического model_E9.joblib, проверка порядка признаков,
3 вероятности, confidence, parity с builder."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "artifacts", "model_E9.joblib"
)


def _load_e9():
    """Load the real E9 model (requires artifacts/model_E9.joblib)."""
    if not os.path.exists(MODEL_PATH):
        pytest.skip("model_E9.joblib not present (artifacts/ not in git)")
    import joblib

    class XGBAdapter:
        def __init__(self, model, feature_names):
            self._model = model
            self.feature_names_in_ = feature_names
            self.classes_ = np.array([-1, 0, 1])

        def predict_proba(self, X):
            X = np.asarray(X, dtype=np.float64)
            if X.ndim == 1:
                X = X.reshape(1, -1)
            return self._model.predict_proba(X)

        def predict(self, X):
            proba = self.predict_proba(X)
            idx = np.argmax(proba, axis=1)
            return self.classes_[idx]

    sys.modules.setdefault("__main__", sys.modules[__name__])
    import __main__

    __main__.XGBAdapter = XGBAdapter
    model = joblib.load(MODEL_PATH)
    return model


def test_e9_loads_and_type():
    """Model loads on CPU, is XGBAdapter wrapping XGBClassifier."""
    m = _load_e9()
    assert hasattr(m, "feature_names_in_")
    assert hasattr(m, "classes_")
    assert list(m.classes_) == [-1, 0, 1]
    assert len(m.feature_names_in_) == 33


def test_e9_feature_order_matches_builder():
    """feature_names_in_ == builder.ALL_FEATURE_NAMES (sorted order)."""
    from src.features.builder import ALL_FEATURE_NAMES

    m = _load_e9()
    assert list(m.feature_names_in_) == list(ALL_FEATURE_NAMES), (
        f"Model expects {list(m.feature_names_in_)[:5]}... "
        f"but builder gives {list(ALL_FEATURE_NAMES)[:5]}..."
    )


def test_e9_feature_order_matches_manifest():
    """feature_names_in_ == model-manifest.json feature_order."""
    import json

    m = _load_e9()
    manifest_path = os.path.join(
        os.path.dirname(__file__), "..", "manifests", "model-manifest.json"
    )
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert list(m.feature_names_in_) == manifest["feature_order"]


def test_e9_predict_proba_shape_and_validity():
    """predict_proba returns (n, 3) with valid probabilities."""
    from src.features.builder import ALL_FEATURE_NAMES, build_features

    m = _load_e9()
    rng = np.random.default_rng(42)
    n = 64
    close = 100.0 * (1.0 + rng.normal(0, 0.0005, n)).cumprod()
    window = np.column_stack(
        [
            rng.normal(0, 0.01, n),
            close * (1 + rng.normal(0, 0.0002, n)),
            close * 1.0003,
            close * 0.9997,
            close,
            rng.lognormal(10, 0.3, n),
        ]
    )
    feats = build_features(window, ts_end_ms=1_700_000_000_000)
    X = np.array([[feats[name] for name in ALL_FEATURE_NAMES]])

    proba = m.predict_proba(X)
    assert proba.shape == (1, 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(proba >= 0)
    assert np.all(proba <= 1)


def test_e9_confidence_computation():
    """Confidence = proba[argmax] (probability of predicted class).

    Matches src/infer.py:199 and API RealDirectionPredictor.
    """
    from src.features.builder import ALL_FEATURE_NAMES, build_features

    m = _load_e9()
    rng = np.random.default_rng(42)
    n = 64
    close = 100.0 * (1.0 + rng.normal(0, 0.0005, n)).cumprod()
    window = np.column_stack(
        [
            rng.normal(0, 0.01, n),
            close * (1 + rng.normal(0, 0.0002, n)),
            close * 1.0003,
            close * 0.9997,
            close,
            rng.lognormal(10, 0.3, n),
        ]
    )
    feats = build_features(window, ts_end_ms=1_700_000_000_000)
    X = np.array([[feats[name] for name in ALL_FEATURE_NAMES]])

    proba = m.predict_proba(X)
    pred = m.predict(X)
    # confidence = probability of the predicted class (matches infer.py)
    pred_idx = {"SELL_HOLD": 0, "NEUTRAL": 1, "BUY_HOLD": 2}[
        {0: "SELL_HOLD", 1: "NEUTRAL", 2: "BUY_HOLD"}[int(pred[0]) + 1]
    ]
    confidence = float(proba[0][pred_idx])
    # Must equal max(proba) since pred = argmax
    assert confidence == float(np.max(proba[0])), (
        f"confidence {confidence} != max(proba) {float(np.max(proba[0]))}"
    )
    assert 0.0 <= confidence <= 1.0
    assert pred[0] in [-1, 0, 1]


def test_e9_deterministic():
    """Same input → same output (deterministic on CPU)."""
    from src.features.builder import ALL_FEATURE_NAMES, build_features

    m = _load_e9()
    rng = np.random.default_rng(99)
    n = 64
    close = 100.0 * (1.0 + rng.normal(0, 0.0005, n)).cumprod()
    window = np.column_stack(
        [
            rng.normal(0, 0.01, n),
            close * (1 + rng.normal(0, 0.0002, n)),
            close * 1.0003,
            close * 0.9997,
            close,
            rng.lognormal(10, 0.3, n),
        ]
    )
    feats = build_features(window, ts_end_ms=1_700_000_000_000)
    X = np.array([[feats[name] for name in ALL_FEATURE_NAMES]])

    p1 = m.predict_proba(X)
    p2 = m.predict_proba(X)
    assert np.array_equal(p1, p2)
