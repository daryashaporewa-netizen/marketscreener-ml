"""DATA-04: тесты генератора меток direction-state.

Объединённый файл (WS-0, 15.12): тесты DATA-пайплайна (`generate_direction_labels`,
колонка `target`) + тесты ML-пайплайна (`make_direction_labels`, колонка `label`).
Логика меток идентична (endpoint, deadband 0.0015, stability 0.6, availability
ts+(H+1)*60000); проверяются оба API.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.data.loader import BAR_INTERVAL_MS
from src.labels.direction import (
    DEADBAND,
    HORIZON_BARS,
    STABILITY_RATIO,
    STEP_MS,
    generate_direction_labels,
    make_direction_labels,
)


# --- DATA-пайплайн (generate_direction_labels) ---
def _make_synthetic_df(closes: list[float], gap_at_index: Optional[int] = None) -> pd.DataFrame:
    timestamps = []
    current_ts = 1_790_812_800_000
    for i in range(len(closes)):
        if gap_at_index is not None and i == gap_at_index:
            current_ts += 5 * STEP_MS
        timestamps.append(current_ts)
        current_ts += STEP_MS

    return pd.DataFrame(
        {
            "instrument": ["TESTCOIN"] * len(closes),
            "timestamp": timestamps,
            "rd_value": [0.1] * len(closes),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [100.0] * len(closes),
            "signal_barrier": [1] * len(closes),
        }
    )


def test_three_classes_and_determinism():
    up = [100.0 + i * 0.05 for i in range(12)]
    flat = [100.55] * 11
    down = [100.55 - i * 0.05 for i in range(12)]
    df = _make_synthetic_df(up + flat + down)

    labels_1, _ = generate_direction_labels(df, horizon=10, deadband_pct=0.002, stability_ratio=0.6)
    labels_2, _ = generate_direction_labels(df, horizon=10, deadband_pct=0.002, stability_ratio=0.6)

    pd.testing.assert_frame_equal(labels_1, labels_2)
    assert set(labels_1["target"].unique()) == {-1, 0, 1}
    expected_avail = labels_1["timestamp"] + 11 * STEP_MS
    assert (labels_1["label_available_timestamp"] == expected_avail).all()


def test_gap_and_tail_exclusion():
    closes = [100.0 + i * 0.05 for i in range(25)]
    df_with_gap = _make_synthetic_df(closes, gap_at_index=12)

    labels, stats = generate_direction_labels(df_with_gap, horizon=10)
    assert stats["excluded_rows_gaps_or_tail"] == 20
    assert len(labels) == 5


def test_forbidden_signal_barrier_ignored():
    closes = [100.0 + i * 0.05 for i in range(20)]
    df_a = _make_synthetic_df(closes)
    df_b = df_a.copy()
    df_b["signal_barrier"] = -1

    labels_a, _ = generate_direction_labels(df_a)
    labels_b, _ = generate_direction_labels(df_b)
    pd.testing.assert_frame_equal(labels_a, labels_b)


# --- ML-пайплайн (make_direction_labels) ---
def _synthetic_trend(n: int = 300, drift: float = 0.0005, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = 1_700_000_000_000 + np.arange(n) * BAR_INTERVAL_MS
    close = 100.0 * (1.0 + drift) ** np.arange(n) + rng.normal(0, 0.01, n)
    return pd.DataFrame(
        {
            "instrument": ["T"] * n,
            "timestamp": ts,
            "close": close,
            "rd_value": rng.normal(0, 0.01, n),
            "open": close * (1 + rng.normal(0, 0.0002, n)),
            "high": close * 1.0002,
            "low": close * 0.9998,
            "volume": rng.lognormal(10, 0.3, n),
        }
    )


def test_labels_reproducible():
    df = _synthetic_trend()
    a = make_direction_labels(df)
    b = make_direction_labels(df)
    pd.testing.assert_frame_equal(a, b)


def test_uptrend_gives_buy_hold():
    df = _synthetic_trend(drift=0.0008)
    labels = make_direction_labels(df)
    mid = labels.iloc[HORIZON_BARS : len(df) - HORIZON_BARS]["label"]
    assert (mid == 1).sum() > 0, "uptrend must contain BUY_HOLD"


def test_downtrend_gives_sell_hold():
    df = _synthetic_trend(drift=-0.0008)
    labels = make_direction_labels(df)
    mid = labels.iloc[HORIZON_BARS : len(df) - HORIZON_BARS]["label"]
    assert (mid == -1).sum() > 0, "downtrend must contain SELL_HOLD"


def test_flat_gives_neutral():
    n = 300
    rng = np.random.default_rng(1)
    ts = 1_700_000_000_000 + np.arange(n) * BAR_INTERVAL_MS
    close = np.full(n, 100.0) + rng.normal(0, 1e-4, n)  # шум << deadband
    df = pd.DataFrame(
        {
            "instrument": ["F"] * n,
            "timestamp": ts,
            "close": close,
            "rd_value": rng.normal(0, 0.01, n),
            "open": close,
            "high": close * 1.00001,
            "low": close * 0.99999,
            "volume": rng.lognormal(10, 0.3, n),
        }
    )
    labels = make_direction_labels(df)
    mid = labels.iloc[HORIZON_BARS : len(df) - HORIZON_BARS]["label"]
    assert (mid == 0).sum() / len(mid) > 0.9


def test_last_h_bars_nan():
    df = _synthetic_trend()
    labels = make_direction_labels(df)
    tail = labels.tail(HORIZON_BARS)
    assert tail["label"].isna().all()


def test_label_available_timestamp():
    """v1.1.0: доступность = закрытие бара t+H = ts + (H+1)*60000."""
    df = _synthetic_trend()
    labels = make_direction_labels(df)
    head = labels.iloc[: len(df) - HORIZON_BARS]
    expected = head["timestamp"] + (HORIZON_BARS + 1) * BAR_INTERVAL_MS
    assert (head["label_available_timestamp"] == expected).all()


def test_signal_barrier_does_not_influence_labels():
    """Критерий ТЗ: signal_barrier не используется в метках."""
    df = _synthetic_trend()
    base = make_direction_labels(df)
    df2 = df.copy()
    df2["signal_barrier"] = np.random.default_rng(7).normal(0, 1, len(df2))
    with_barrier = make_direction_labels(df2)
    pd.testing.assert_frame_equal(base, with_barrier)


def test_gap_window_labels_nan():
    """v1.0.1 (EDA DATA, 12.12): окно метки, задевающее разрыв сетки, не размечается."""
    n = 300
    rng = np.random.default_rng(5)
    ts = 1_700_000_000_000 + np.arange(n) * BAR_INTERVAL_MS
    ts[150:] += 30 * BAR_INTERVAL_MS  # разрыв: переход 149 -> 150 > 60000 мс
    close = 100.0 * (1.0 + 0.0008) ** np.arange(n) + rng.normal(0, 0.01, n)
    df = pd.DataFrame(
        {
            "instrument": ["G"] * n,
            "timestamp": ts,
            "close": close,
            "rd_value": rng.normal(0, 0.01, n),
            "open": close * 0.9999,
            "high": close * 1.0002,
            "low": close * 0.9998,
            "volume": rng.lognormal(10, 0.3, n),
        }
    )
    labels = make_direction_labels(df)
    # окно t+1..t+H содержит переход 149->150 при t in [140, 149]
    for t in range(150 - HORIZON_BARS, 150):
        assert np.isnan(labels.iloc[t]["label"]), f"bar {t} must be unlabeled (gap window)"
    # бар 150: окно целиком после разрыва — размечается (uptrend -> BUY_HOLD)
    assert labels.iloc[150]["label"] == 1
    # бар 139: окно целиком до разрыва — размечается
    assert not np.isnan(labels.iloc[139]["label"])


def test_deadband_param_respected():
    df = _synthetic_trend(drift=0.0001)  # слабая трендовость
    strict = make_direction_labels(df, deadband=DEADBAND)
    lax = make_direction_labels(df, deadband=0.00001)
    n_neutral_strict = int((strict["label"] == 0).sum())
    n_neutral_lax = int((lax["label"] == 0).sum())
    assert n_neutral_strict >= n_neutral_lax
    _ = STABILITY_RATIO
