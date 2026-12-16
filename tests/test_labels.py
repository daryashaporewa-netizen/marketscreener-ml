from typing import Optional
import pandas as pd
from src.labels.direction import STEP_MS, generate_direction_labels

def _make_synthetic_df(closes: list[float], gap_at_index: Optional[int] = None) -> pd.DataFrame:
    timestamps = []
    current_ts = 1_790_812_800_000
    for i in range(len(closes)):
        if gap_at_index is not None and i == gap_at_index:
            current_ts += 5 * STEP_MS
        timestamps.append(current_ts)
        current_ts += STEP_MS

    return pd.DataFrame({
        "instrument": ["TESTCOIN"] * len(closes),
        "timestamp": timestamps,
        "rd_value": [0.1] * len(closes),
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": [100.0] * len(closes),
        "signal_barrier": [1] * len(closes),
    })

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
