
from __future__ import annotations

import numpy as np

from src.service.feature_builder import FeatureBuilder
from src.service.model_loader import LoadedModel
from src.service.schemas import (
    CLASS_NAMES,
    CLASS_TO_CODE,
    CODE_TO_CLASS,
    Reason,
    DirectionPrediction,
)


class RealDirectionPredictor:

    def __init__(self, model: LoadedModel, builder: FeatureBuilder, schema_version: str) -> None:
        self._model = model
        self._builder = builder
        self.model_version = model.model_version
        self.schema_version = schema_version

    @property
    def label_definition_version(self) -> str | None:
        return self._model.label_definition_version

    @property
    def dataset_manifest_hash(self) -> str | None:
        return self._model.dataset_manifest_hash

    @property
    def feature_schema_version(self) -> str:
        return self._model.feature_schema_version

    @property
    def is_placeholder(self) -> bool:
        return self._builder.is_placeholder

    def _resolve_reason(self) -> str:
        if self._builder.is_placeholder:
            return Reason.PLACEHOLDER_NOT_TRADING_MODEL
        return Reason.MODEL_PREDICTION

    def predict(self, window: np.ndarray,
                *, window_end_ms: int | None = None) -> DirectionPrediction:
        features = self._builder.transform(window, window_end_ms)
        features = np.asarray(features, dtype=np.float64)

        expected_n = len(self._model.feature_names)
        if expected_n and features.shape[0] != expected_n:
            raise ValueError(
                f"feature builder дал {features.shape[0]} признаков, модель ожидает {expected_n}"
            )

        proba = np.asarray(self._model.estimator.predict_proba(features.reshape(1, -1))[0],
                           dtype=np.float64)
        if proba.shape[0] != len(CLASS_NAMES):
            raise ValueError(
                f"predict_proba вернул {proba.shape[0]} классов, ожидалось {len(CLASS_NAMES)}"
            )

        ordered_codes = tuple(self._model.classes)
        if ordered_codes != (-1, 0, 1):
            raise ValueError(
                f"classes модели должны быть (-1,0,1) в этом порядке, получено {ordered_codes}"
            )
        probs = {CODE_TO_CLASS[code]: float(proba[i]) for i, code in enumerate(ordered_codes)}

        best_class = max(probs, key=probs.get)
        state = CLASS_TO_CODE[best_class]

        pred = DirectionPrediction(
            state=state,
            confidence=probs[best_class],
            probabilities=probs,
            reason=self._resolve_reason(),
        )

        pred.check_self_consistent()
        return pred
