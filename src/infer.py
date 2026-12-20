"""ML-07: инференс по контракту [64][6] (docs/contracts.md, API-01).

Вход: window (64, 6), порядок колонок [rd_value, open, high, low, close, volume],
строки от старых к новым, последняя строка = бар t.
Вывод: READY -> (class, confidence) | WARMUP/STALE/INVALID -> диагностический
статус БЕЗ сигнала (критерий 1 ТЗ: invalid/разрывы — только диагностический статус).

Правила:
- версия модели из артефакта сверяется с ожидаемой (model-manifest.json);
- идемпотентность: key = instrument|timeframe|window_end|model_version;
- разрывы сетки (gap) — диагностический статус, без арифметического заполнения;
- незакрытый бар (window_end ближе к текущему времени, чем бар-интервал) —
  диагностический статус, не считается закрытым.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.builder import LOOKBACK_STEPS, build_features

TIMEFRAME = "1m"
BAR_INTERVAL_MS = 60_000
# Порог свежести: 15 минут (ТЗ, ответ заказчика 15.12; ранее 5 минут).
MAX_STALENESS_MS = 900_000

STATE_READY = "READY"
STATE_WARMUP = "WARMUP"
STATE_STALE = "STALE"
STATE_INVALID = "INVALID"

REASON_OK = "OK"
REASON_WARMUP = "NO_SIGNAL_WARMUP"
REASON_STALE = "NO_SIGNAL_STALE"
REASON_INVALID_SHAPE = "NO_SIGNAL_INVALID_SHAPE"
REASON_INVALID_VALUES = "NO_SIGNAL_INVALID_VALUES"
REASON_GAP = "NO_SIGNAL_GAP"
REASON_UNCLOSED = "NO_SIGNAL_UNCLOSED"
REASON_VERSION_MISMATCH = "NO_SIGNAL_VERSION_MISMATCH"

CLASS_NAMES = ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]


class InferenceResult:
    def __init__(
        self,
        state: str,
        reason: str,
        class_name: str | None = None,
        confidence: float | None = None,
        n_points: int = 0,
    ) -> None:
        self.state = state
        self.reason = reason
        self.class_name = class_name
        self.confidence = confidence
        self.n_points = n_points

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "reason": self.reason,
            "class": self.class_name,
            "confidence": self.confidence,
            "n_points": self.n_points,
        }


def validate_window(
    window: np.ndarray,
    expected_version: str | None = None,
    model_version: str | None = None,
    now_ms: int | None = None,
    window_end_ms: int | None = None,
    max_staleness_ms: int = MAX_STALENESS_MS,
) -> InferenceResult | None:
    """Возвращает диагностический результат, если окно не READY; иначе None."""
    w = np.asarray(window, dtype=float)
    if w.ndim != 2 or w.shape[1] != 6:
        return InferenceResult(STATE_INVALID, REASON_INVALID_SHAPE, n_points=int(w.size))
    n = w.shape[0]
    if n < LOOKBACK_STEPS:
        return InferenceResult(STATE_WARMUP, REASON_WARMUP, n_points=n)
    if not np.isfinite(w).all():
        return InferenceResult(STATE_INVALID, REASON_INVALID_VALUES, n_points=n)
    if expected_version and model_version and model_version != expected_version:
        return InferenceResult(STATE_INVALID, REASON_VERSION_MISMATCH, n_points=n)
    if now_ms is not None and window_end_ms is not None:
        if now_ms - window_end_ms > max_staleness_ms:
            return InferenceResult(STATE_STALE, REASON_STALE, n_points=n)
        if now_ms - window_end_ms < BAR_INTERVAL_MS:
            return InferenceResult(STATE_INVALID, REASON_UNCLOSED, n_points=n)
    return None


def _has_gap(window: np.ndarray, timestamps: np.ndarray | None) -> bool:
    """Разрывы сетки: если timestamp'ы баров даны — проверяем шаг 60000 мс."""
    if timestamps is None:
        return False
    ts = np.asarray(timestamps, dtype=np.int64)
    if ts.size < 2:
        return False
    return bool((np.diff(ts) != BAR_INTERVAL_MS).any())


def _model_feature_names(model) -> list[str] | None:
    """Набор признаков модели: Booster.feature_name() или sklearn feature_names_in_."""
    fn = getattr(model, "feature_name", None)
    if callable(fn):
        try:
            names = fn()
            if names:
                return [str(x) for x in names]
        except Exception:
            pass
    fni = getattr(model, "feature_names_in_", None)
    if fni is not None:
        return [str(x) for x in fni]
    return None


def infer(
    model,
    window: np.ndarray,
    instrument: str,
    window_end_ms: int,
    now_ms: int | None = None,
    timestamps: np.ndarray | None = None,
    expected_version: str | None = None,
    model_version: str | None = None,
    max_staleness_ms: int = MAX_STALENESS_MS,
) -> InferenceResult:
    """Единая точка входа инференса (используется сервисом и тестами)."""
    diag = validate_window(
        window,
        expected_version=expected_version,
        model_version=model_version,
        now_ms=now_ms,
        window_end_ms=window_end_ms,
        max_staleness_ms=max_staleness_ms,
    )
    if diag is not None:
        return diag
    if _has_gap(window, timestamps):
        return InferenceResult(STATE_INVALID, REASON_GAP, n_points=window.shape[0])

    feats = build_features(window, ts_end_ms=window_end_ms)
    feat_names = _model_feature_names(model) or sorted(feats.keys())
    X = pd.DataFrame([feats])[feat_names]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
    else:  # lightgbm.Booster: predict возвращает вероятности классов
        proba = np.asarray(model.predict(X))
        proba = proba[0] if proba.ndim == 2 else proba
    idx = int(np.argmax(proba))
    return InferenceResult(
        STATE_READY,
        REASON_OK,
        class_name=CLASS_NAMES[idx],
        confidence=round(float(proba[idx]), 4),
        n_points=window.shape[0],
    )


def predict_window(
    model,
    window: np.ndarray,
    window_end_ms: int,
    now_ms: int | None = None,
) -> dict:
    """ML-07: offline-точка входа для parity offline=online (PR #43).

    Принимает окно (64, 6) и возвращает state/confidence/probabilities.
    probabilities = dict {class_name: prob} для всех 3 классов.
    """
    diag = validate_window(window, now_ms=now_ms, window_end_ms=window_end_ms)
    if diag is not None:
        return {
            "state": diag.state,
            "reason": diag.reason,
            "confidence": None,
            "probabilities": None,
        }
    feats = build_features(window, ts_end_ms=window_end_ms)
    feat_names = _model_feature_names(model) or sorted(feats.keys())
    X = pd.DataFrame([feats])[feat_names]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
    else:
        proba = np.asarray(model.predict(X))
        proba = proba[0] if proba.ndim == 2 else proba
    idx = int(np.argmax(proba))
    probabilities = {CLASS_NAMES[i]: round(float(proba[i]), 6) for i in range(len(proba))}
    return {
        "state": STATE_READY,
        "reason": REASON_OK,
        "class": CLASS_NAMES[idx],
        "confidence": round(float(proba[idx]), 6),
        "probabilities": probabilities,
    }


def idempotency_key(instrument: str, timeframe: str, window_end_ms: int, model_version: str) -> str:
    return f"{instrument}|{timeframe}|{window_end_ms}|{model_version}"
