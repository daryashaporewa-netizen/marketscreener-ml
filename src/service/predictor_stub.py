
from __future__ import annotations

import numpy as np

from src.service.schemas import (
    CLASS_NAMES,
    CODE_TO_CLASS,
    IDX_CLOSE,
    IDX_OPEN,
    Reason,
    DirectionPrediction,
)

STUB_MODEL_VERSION = "stub-1"


class StubDirectionPredictor:

    model_version: str = STUB_MODEL_VERSION

    def __init__(self, schema_version: str, threshold: float = 1e-4) -> None:
        self.schema_version = schema_version
        self._threshold = threshold

    def predict(self, window: np.ndarray,
                *, window_end_ms: int | None = None) -> DirectionPrediction:
        drift = float(np.sum(window[:, IDX_CLOSE] - window[:, IDX_OPEN]))

        if drift > self._threshold:
            code = 1
        elif drift < -self._threshold:
            code = -1
        else:
            code = 0

        dominant = 0.61
        rest = (1.0 - dominant) / 2.0
        probs = {name: rest for name in CLASS_NAMES}
        probs[CODE_TO_CLASS[code]] = dominant

        pred = DirectionPrediction(
            state=code,
            confidence=probs[CODE_TO_CLASS[code]],
            probabilities=probs,
            reason=Reason.STUB_DETERMINISTIC,
        )
        pred.check_self_consistent()
        return pred
