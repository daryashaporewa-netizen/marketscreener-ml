"""ML-03: тесты временного разбиения с purge/embargo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loader import BAR_INTERVAL_MS
from src.labels.direction import HORIZON_BARS, make_direction_labels
from src.split import time_split


def _df(n: int = 1000, symbols: tuple = ("S1", "S2")) -> pd.DataFrame:
    frames = []
    for s in symbols:
        frames.append(
            pd.DataFrame(
                {
                    "instrument": [s] * n,
                    "timestamp": 1_700_000_000_000 + np.arange(n) * BAR_INTERVAL_MS,
                    "close": 100.0 + np.random.default_rng(hash(s) % 100).normal(0, 0.1, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_no_overlap_and_chronology():
    df = _df()
    parts = time_split(df)
    for s in ("S1", "S2"):
        tr = parts["train"][parts["train"]["instrument"] == s]["timestamp"]
        va = parts["val"][parts["val"]["instrument"] == s]["timestamp"]
        te = parts["test"][parts["test"]["instrument"] == s]["timestamp"]
        assert tr.is_monotonic_increasing
        assert tr.max() < va.min() < va.max() < te.min()
        # непересечение
        assert len(set(tr) & set(va)) == 0
        assert len(set(va) & set(te)) == 0


def test_embargo_covers_label_horizon():
    """Критерий 2 ТЗ: метки train/val известны ДО начала следующего сегмента."""
    df = _df()
    labeled = make_direction_labels(df)
    parts = time_split(labeled)
    for s in ("S1", "S2"):
        tr = parts["train"][parts["train"]["instrument"] == s]
        va = parts["val"][parts["val"]["instrument"] == s]
        te = parts["test"][parts["test"]["instrument"] == s]
        assert tr["label_available_timestamp"].max() < va["timestamp"].min()
        assert va["label_available_timestamp"].max() < te["timestamp"].min()


def test_embargo_must_cover_horizon():
    df = _df(n=200)
    with pytest.raises(ValueError):
        time_split(df, embargo_bars=HORIZON_BARS - 1)


def test_split_fractions():
    df = _df(n=1000)
    parts = time_split(df)
    total = len(df)
    assert len(parts["test"]) > 0.15 * total
