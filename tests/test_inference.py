"""API-02/03 + ML-07: тесты инференса по контракту [64][6]."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.loader import BAR_INTERVAL_MS
from src.infer import (
    CLASS_NAMES,
    REASON_GAP,
    REASON_INVALID_SHAPE,
    REASON_INVALID_VALUES,
    REASON_STALE,
    REASON_UNCLOSED,
    REASON_VERSION_MISMATCH,
    REASON_WARMUP,
    STATE_INVALID,
    STATE_READY,
    STATE_STALE,
    STATE_WARMUP,
    idempotency_key,
    infer,
)


def test_ready_window_gives_signal(model, windows):
    w = windows["windows"]["ready"]
    r = infer(
        model,
        np.asarray(w["features"], dtype=float),
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
        model_version="0.0.0-fixture",
        expected_version="0.0.0-fixture",
    )
    assert r.state == STATE_READY
    assert r.class_name in CLASS_NAMES
    assert 0.0 < r.confidence <= 1.0
    assert r.n_points == 64


def test_warmup_no_signal(model, windows):
    w = windows["windows"]["warmup"]
    r = infer(
        model,
        np.asarray(w["features"], dtype=float),
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
    )
    assert r.state == STATE_WARMUP
    assert r.reason == REASON_WARMUP
    assert r.class_name is None


def test_invalid_shape_no_signal(model, windows):
    w = windows["windows"]["invalid_shape"]
    r = infer(
        model,
        np.asarray(w["features"], dtype=float),
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
    )
    assert r.state == STATE_INVALID
    assert r.reason == REASON_INVALID_SHAPE
    assert r.class_name is None


def test_invalid_values_no_signal(model, windows):
    w = windows["windows"]["invalid_values"]
    r = infer(
        model,
        np.asarray(w["features"], dtype=float),
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
    )
    assert r.state == STATE_INVALID
    assert r.reason == REASON_INVALID_VALUES


def test_stale_no_signal(model, windows):
    w = windows["windows"]["stale"]
    r = infer(
        model,
        np.asarray(w["features"], dtype=float),
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
    )
    assert r.state == STATE_STALE
    assert r.reason == REASON_STALE


def test_unclosed_bar_not_treated_as_closed(model, windows):
    """Критерий ТЗ: незакрытый бар не считается закрытым."""
    w = windows["windows"]["unclosed"]
    r = infer(
        model,
        np.asarray(w["features"], dtype=float),
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
    )
    assert r.reason == REASON_UNCLOSED
    assert r.class_name is None


def test_gap_no_signal(model, windows):
    """Разрывы — диагностический статус, без арифметического заполнения."""
    w = windows["windows"]["ready"]
    feats = np.asarray(w["features"], dtype=float)
    ts = np.arange(
        w["window_end_timestamp"] - 63 * BAR_INTERVAL_MS,
        w["window_end_timestamp"] + BAR_INTERVAL_MS,
        BAR_INTERVAL_MS,
    )
    ts[30] += 5 * BAR_INTERVAL_MS  # разрыв сетки
    r = infer(
        model,
        feats,
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
        timestamps=ts,
    )
    assert r.reason == REASON_GAP
    assert r.class_name is None


def test_version_mismatch_no_signal(model, windows):
    w = windows["windows"]["ready"]
    r = infer(
        model,
        np.asarray(w["features"], dtype=float),
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
        expected_version="9.9.9",
        model_version="0.0.0-fixture",
    )
    assert r.reason == REASON_VERSION_MISMATCH


def test_idempotency_key_stable():
    k1 = idempotency_key("EURUSD", "1m", 1_700_000_123_456, "1.0.0")
    k2 = idempotency_key("EURUSD", "1m", 1_700_000_123_456, "1.0.0")
    k3 = idempotency_key("EURUSD", "1m", 1_700_000_123_457, "1.0.0")
    assert k1 == k2
    assert k1 != k3


def test_result_dict_serializable(model, windows):
    w = windows["windows"]["ready"]
    r = infer(
        model,
        np.asarray(w["features"], dtype=float),
        instrument=w["instrument"],
        window_end_ms=w["window_end_timestamp"],
        now_ms=windows["now_ms"],
    )
    d = r.to_dict()
    assert set(d) == {"state", "reason", "class", "confidence", "n_points"}
    _ = pytest
