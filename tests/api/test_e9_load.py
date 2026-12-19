from __future__ import annotations

import os

import numpy as np
import pytest

from src.service.model_loader import _load_joblib

ARTIFACT = os.path.join(
    os.path.dirname(__file__), "..", "..", "artifacts", "model_E9.joblib"
)


@pytest.mark.skipif(
    not os.path.exists(ARTIFACT),
    reason="artifacts/model_E9.joblib не в git (NDA, закрытый канал ML-07)",
)
def test_e9_loads_through_shim():
    estimator, names, _ = _load_joblib(ARTIFACT)
    assert hasattr(estimator, "predict_proba")
    assert len(names) == 33
    assert list(names) == sorted(names)


@pytest.mark.skipif(
    not os.path.exists(ARTIFACT),
    reason="artifacts/model_E9.joblib не в git (NDA, закрытый канал ML-07)",
)
def test_e9_predict_proba_is_valid_softmax():
    estimator, names, _ = _load_joblib(ARTIFACT)
    proba = np.asarray(estimator.predict_proba(np.zeros((1, len(names)))), dtype=np.float64)
    assert proba.shape == (1, 3)
    assert abs(float(proba.sum()) - 1.0) < 1e-6
    assert (proba >= 0).all() and (proba <= 1).all()


@pytest.mark.skipif(
    not os.path.exists(ARTIFACT),
    reason="artifacts/model_E9.joblib не в git (NDA, закрытый канал ML-07)",
)
def test_e9_classes_match_contract_order():
    estimator, _, _ = _load_joblib(ARTIFACT)
    assert tuple(int(c) for c in estimator.classes_) == (-1, 0, 1)
