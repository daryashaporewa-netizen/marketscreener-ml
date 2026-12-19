"""XGBAdapter: sklearn-compatible wrapper for XGBoost XGBClassifier.

Defined in src/ (not __main__) so that joblib-serialized artifacts can be
loaded in any process without a __main__ shim.
"""
from __future__ import annotations

import numpy as np


class XGBAdapter:
    """Sklearn-compatible adapter for XGBoost XGBClassifier.

    predict_proba returns (n, 3) in class order [-1, 0, 1]
    (SELL_HOLD, NEUTRAL, BUY_HOLD).
    """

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
