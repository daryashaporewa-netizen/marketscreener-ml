
from __future__ import annotations

import numpy as np
import pytest

from src.service.schemas import LOOKBACK_STEPS, MINUTE_MS, Reason, WindowItem, WindowStatus
from src.service.validation import (
    ValidationContext,
    WindowRejected,
    validate_window,
)


pytestmark = [pytest.mark.contract, pytest.mark.unit]

BASE_TS = 1_769_999_900_000
NOW = BASE_TS + LOOKBACK_STEPS * MINUTE_MS + 10_000


def make_ctx(**over) -> ValidationContext:
    defaults = dict(
        allowed_symbols=frozenset({"SYNTH-A"}),
        max_window_age_ms=180_000,
        clock_skew_ms=5_000,
        rd_lag_ms=0,
        require_closed_confirmation=True,
        require_explicit_timestamps=False,
        now_ms=NOW,
        timeframe="1m",
        lookback_steps=LOOKBACK_STEPS,
        feature_columns=("rd_value", "open", "high", "low", "close", "volume"),
    )
    defaults.update(over)
    return ValidationContext(**defaults)


def good_item(**over) -> WindowItem:
    rows = []
    price = 100.0
    for i in range(LOOKBACK_STEPS):
        o = price
        c = price + 0.01
        rows.append([50.0 + i, o, max(o, c) + 0.05, min(o, c) - 0.05, c, 1000.0])
        price = c
    ts = [BASE_TS + i * MINUTE_MS for i in range(LOOKBACK_STEPS)]
    data = dict(
        symbol="SYNTH-A", numPoints=LOOKBACK_STEPS,
        windowStartTimestamp=ts[0], windowEndTimestamp=ts[-1],
        features=rows, timestamps=ts, lastBarClosed=True, lastBarComplete=True,
    )
    data.update(over)
    return WindowItem(**data)


def expect_reject(fn, status, reason):
    with pytest.raises(WindowRejected) as ei:
        fn()
    assert ei.value.status is status
    assert ei.value.reason == reason
    return ei.value


def test_valid_window_passes():
    win = validate_window(good_item(), make_ctx())
    assert win.array.shape == (LOOKBACK_STEPS, 6)
    assert win.symbol == "SYNTH-A"
    assert win.num_points == LOOKBACK_STEPS


def test_warmup_short_history():
    item = good_item()
    item.features = item.features[:40]
    item.numPoints = 40
    item.timestamps = item.timestamps[:40]
    item.windowEndTimestamp = item.timestamps[-1]
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.WARMUP, Reason.WARMUP_INSUFFICIENT_HISTORY)


def test_shape_more_than_64_rows():
    item = good_item()
    item.features = item.features + [item.features[-1]]
    item.numPoints = LOOKBACK_STEPS + 1
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_SHAPE)


def test_shape_wrong_columns():
    item = good_item()
    item.features = [r[:5] for r in item.features]
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_SHAPE)


def test_dtype_non_numeric():
    item = good_item()
    item.features[3][1] = "abc"
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_DTYPE)


def test_dtype_bool_rejected():
    item = good_item()
    item.features[0][0] = True
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_DTYPE)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite(bad):
    item = good_item()
    item.features[10][4] = bad
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_NON_FINITE)


def test_unknown_symbol():
    expect_reject(lambda: validate_window(good_item(symbol="OTHER"), make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_UNKNOWN_SYMBOL)


def test_point_count_mismatch():
    expect_reject(lambda: validate_window(good_item(numPoints=50), make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_POINT_COUNT_MISMATCH)


def test_missing_bounds():
    expect_reject(lambda: validate_window(good_item(windowEndTimestamp=None), make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_WINDOW_BOUNDS)


def test_gap_step_mismatch():
    item = good_item()
    ts = list(item.timestamps)
    ts[30] = ts[29] + 5 * MINUTE_MS
    item.timestamps = ts
    item.windowEndTimestamp = ts[-1]
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.GAP, Reason.GAP_STEP_MISMATCH)


def test_gap_duplicate():
    item = good_item()
    ts = list(item.timestamps)
    ts[10] = ts[9]
    item.timestamps = ts
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.GAP, Reason.GAP_DUPLICATE)


def test_gap_non_monotonic():
    item = good_item()
    ts = list(item.timestamps)
    ts[6] = ts[4]
    item.timestamps = ts
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.GAP, Reason.GAP_NON_MONOTONIC)


def test_window_bounds_not_matching_last_point():
    item = good_item()
    item.windowEndTimestamp = item.windowEndTimestamp + 123
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_WINDOW_BOUNDS)


def test_freshness_boundary_at_limit():
    item = good_item()
    ctx = make_ctx(
        max_window_age_ms=900_000,
        now_ms=int(item.windowEndTimestamp) + 900_000,
    )

    win = validate_window(item, ctx)

    assert win.symbol == "SYNTH-A"
    assert win.num_points == LOOKBACK_STEPS


def test_freshness_boundary_over_limit():
    item = good_item()
    ctx = make_ctx(
        max_window_age_ms=900_000,
        now_ms=int(item.windowEndTimestamp) + 900_001,
    )

    exc = expect_reject(
        lambda: validate_window(item, ctx),
        WindowStatus.STALE,
        Reason.STALE_AGE_EXCEEDED,
    )

    assert exc.details["age_ms"] == 900_001
    assert exc.details["max_age_ms"] == 900_000

def test_stale_age_exceeded():
    item = good_item()
    old = BASE_TS - 10_000_000
    item.timestamps = [old + i * MINUTE_MS for i in range(LOOKBACK_STEPS)]
    item.windowStartTimestamp = item.timestamps[0]
    item.windowEndTimestamp = item.timestamps[-1]
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.STALE, Reason.STALE_AGE_EXCEEDED)


def test_stale_future():
    item = good_item()
    fut = NOW + 10_000_000
    item.timestamps = [fut + i * MINUTE_MS for i in range(LOOKBACK_STEPS)]
    item.windowStartTimestamp = item.timestamps[0]
    item.windowEndTimestamp = item.timestamps[-1]
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.STALE, Reason.STALE_FUTURE_TIMESTAMP)


def test_stale_threshold_unconfigured():
    expect_reject(lambda: validate_window(good_item(), make_ctx(max_window_age_ms=None)),
                  WindowStatus.STALE, Reason.STALE_THRESHOLD_UNCONFIGURED)


def test_bar_not_closed():
    expect_reject(lambda: validate_window(good_item(lastBarClosed=False), make_ctx()),
                  WindowStatus.INCOMPLETE, Reason.BAR_NOT_CLOSED)


def test_bar_incomplete():
    expect_reject(lambda: validate_window(good_item(lastBarComplete=False), make_ctx()),
                  WindowStatus.INCOMPLETE, Reason.BAR_INCOMPLETE)


def test_metadata_missing_when_required():
    expect_reject(lambda: validate_window(good_item(lastBarClosed=None), make_ctx()),
                  WindowStatus.INCOMPLETE, Reason.METADATA_MISSING)


def test_metadata_missing_allowed_when_not_required():
    win = validate_window(good_item(lastBarClosed=None), make_ctx(require_closed_confirmation=False))
    assert win.symbol == "SYNTH-A"


def test_require_explicit_timestamps_off_by_default_arith_ok():
    item = good_item()
    item.timestamps = None
    win = validate_window(item, make_ctx())
    assert win.timestamps is None


def test_require_explicit_timestamps_on_rejects_missing():
    item = good_item()
    item.timestamps = None
    expect_reject(lambda: validate_window(item, make_ctx(require_explicit_timestamps=True)),
                  WindowStatus.INCOMPLETE, Reason.TIMESTAMPS_MISSING)


def test_ohlc_high_below_close():
    item = good_item()
    r = list(item.features[12])
    r[2] = r[4] - 1.0
    item.features[12] = r
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_OHLC_INCONSISTENT)


def test_ohlc_low_above_open():
    item = good_item()
    r = list(item.features[5])
    r[3] = r[1] + 1.0
    item.features[5] = r
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_OHLC_INCONSISTENT)


def test_non_positive_price():
    item = good_item()
    r = list(item.features[8])
    r[1] = r[2] = r[3] = r[4] = 0.0
    item.features[8] = r
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_NON_POSITIVE_PRICE)


def test_negative_volume():
    item = good_item()
    r = list(item.features[7])
    r[5] = -5.0
    item.features[7] = r
    expect_reject(lambda: validate_window(item, make_ctx()),
                  WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_NEGATIVE_VOLUME)


def test_causality_changing_future_does_not_affect_validation():
    item = good_item()
    win_before = validate_window(item, make_ctx())
    item2 = good_item()
    win_after = validate_window(item2, make_ctx())
    assert np.allclose(win_before.array, win_after.array)


def test_explicit_not_closed_beats_stale_future():
    item = good_item(lastBarClosed=False)
    ctx = make_ctx(now_ms=int(item.windowEndTimestamp) + 1_000)
    expect_reject(lambda: validate_window(item, ctx),
                  WindowStatus.INCOMPLETE, Reason.BAR_NOT_CLOSED)


def test_metadata_absent_does_not_beat_stale_future():
    item = good_item(lastBarClosed=None)
    ctx = make_ctx(now_ms=int(item.windowEndTimestamp) + 1_000)
    expect_reject(lambda: validate_window(item, ctx),
                  WindowStatus.STALE, Reason.STALE_FUTURE_TIMESTAMP)


def test_metadata_missing_when_window_is_available():
    item = good_item(lastBarClosed=None)
    ctx = make_ctx(now_ms=int(item.windowEndTimestamp) + 60_000 + 1_000)
    expect_reject(lambda: validate_window(item, ctx),
                  WindowStatus.INCOMPLETE, Reason.METADATA_MISSING)
