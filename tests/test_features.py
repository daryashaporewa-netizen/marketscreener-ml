"""ML-02: тесты feature builder (causality, train==inference parity, валидация)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.builder import (
    ALL_FEATURE_NAMES,
    FEATURE_COLUMNS,
    FEATURE_NAMES,
    LOOKBACK_STEPS,
    build_features,
    build_features_df,
)


def _window(n: int = LOOKBACK_STEPS, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    close = 100.0 * (1.0 + rng.normal(0, 0.0005, n)).cumprod()
    return np.column_stack(
        [
            rng.normal(0, 0.01, n),
            close * (1 + rng.normal(0, 0.0002, n)),
            close * 1.0003,
            close * 0.9997,
            close,
            rng.lognormal(10, 0.3, n),
        ]
    )


def test_feature_count_and_names():
    f = build_features(_window(), ts_end_ms=1_700_000_000_000)
    assert len(f) == len(ALL_FEATURE_NAMES) == 33
    assert set(f.keys()) == set(ALL_FEATURE_NAMES)
    assert list(f.keys()) == ALL_FEATURE_NAMES
    assert all(np.isfinite(v) for v in f.values())
    # base 23 всегда finite (без ts, короткое окно)
    f_base = build_features(_window())
    assert all(np.isfinite(f_base[k]) for k in FEATURE_NAMES)
    assert len(FEATURE_NAMES) == 23


def test_causality_future_does_not_matter():
    """Признаки бара t не зависят от баров после t (в окне их нет по построению):
    изменение самых СТАРЫХ баров окна меняет признаки, а признаки для t,
    построенные по данным df до t, не зависят от изменения данных после t."""
    df = pd.DataFrame(
        {
            "instrument": ["C"] * 200,
            "timestamp": 1_700_000_000_000 + np.arange(200) * 60000,
            "close": 100.0 * (1.0 + np.random.default_rng(1).normal(0, 0.0005, 200)).cumprod(),
            "rd_value": np.random.default_rng(2).normal(0, 0.01, 200),
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "volume": 1e6,
        }
    )
    df2 = df.copy()
    df2.loc[150:, "close"] = df2.loc[150:, "close"] * 1.05  # изменение "будущего"
    f1 = build_features_df(df)
    f2 = build_features_df(df2)
    t = 100
    assert f1.iloc[t - 20]["ret_10"] == f2.iloc[t - 20]["ret_10"]
    assert f1.iloc[t - 20]["ret_20"] == f2.iloc[t - 20]["ret_20"]


def test_offline_online_parity():
    """build_features(окно) == строка build_features_df для того же бара t."""
    df = pd.DataFrame(
        {
            "instrument": ["P"] * 100,
            "timestamp": 1_700_000_000_000 + np.arange(100) * 60000,
            "close": 100.0 * (1.0 + np.random.default_rng(3).normal(0, 0.0005, 100)).cumprod(),
            "rd_value": np.random.default_rng(4).normal(0, 0.01, 100),
            "open": 0.0,
            "high": 0.0,
            "low": 0.0,
            "volume": 1e6,
        }
    )
    df["open"] = df["close"] * 0.9999
    df["high"] = df["close"] * 1.0002
    df["low"] = df["close"] * 0.9998
    t = 80
    window = df.iloc[t - LOOKBACK_STEPS + 1 : t + 1][FEATURE_COLUMNS].to_numpy(dtype=float)
    online = build_features(window, ts_end_ms=int(df["timestamp"].iloc[t]))
    offline = build_features_df(df).iloc[t - 20]
    for k in ALL_FEATURE_NAMES:
        assert abs(online[k] - offline[k]) < 1e-12, k


def test_extended_feature_formulas():
    """Проверка формул extended-признаков (window + time) на прямом вычислении."""
    n = 100
    rng = np.random.default_rng(11)
    close = 100.0 * (1.0 + rng.normal(0, 0.0005, n)).cumprod()
    df = pd.DataFrame(
        {
            "instrument": ["E"] * n,
            "timestamp": 1_700_000_000_000 + np.arange(n) * 60000,
            "close": close,
            "rd_value": np.random.default_rng(12).normal(0, 0.01, n),
            "open": 0.0,
            "high": 0.0,
            "low": 0.0,
            "volume": 1e6,
        }
    )
    df["open"] = df["close"] * 0.9999
    df["high"] = df["close"] * 1.0002
    df["low"] = df["close"] * 0.9998
    t = 80
    window = df.iloc[t - LOOKBACK_STEPS + 1 : t + 1][FEATURE_COLUMNS].to_numpy(dtype=float)
    ts = int(df["timestamp"].iloc[t])
    f = build_features(window, ts_end_ms=ts)
    assert abs(f["ret_30"] - (close[t] / close[t - 30] - 1.0)) < 1e-12
    assert abs(f["ret_60"] - (close[t] / close[t - 60] - 1.0)) < 1e-12
    assert abs(f["rd_sign"] - np.sign(df["rd_value"].iloc[t])) < 1e-12
    mod = (ts // 60000) % 1440
    assert abs(f["hour_sin"] - np.sin(2 * np.pi * mod / 1440)) < 1e-12
    assert abs(f["hour_cos"] - np.cos(2 * np.pi * mod / 1440)) < 1e-12
    assert abs(f["dow"] - ((ts // 86400000) % 7)) < 1e-12


def test_gap_windows_excluded_offline():
    """v1.0.1 (EDA DATA, 12.12): строки, чьё 64-баровое окно задевает разрыв, исключаются."""
    n = 200
    ts = 1_700_000_000_000 + np.arange(n) * 60000
    ts[150:] += 30 * 60000  # разрыв: переход 149 -> 150
    rng = np.random.default_rng(6)
    close = 100.0 * (1.0 + rng.normal(0, 0.0005, n)).cumprod()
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
    out = build_features_df(df)
    out_ts = set(out["timestamp"])
    # окно бара t (start..t) содержит переход 149->150 при t in [150, 212] -> все исключены
    assert ts[150] not in out_ts
    assert ts[199] not in out_ts
    # бар 149 (последний до разрыва) и 148 — на месте
    assert ts[149] in out_ts
    assert ts[148] in out_ts
    # все оставшиеся таймстемпы — из исходника, без дублей
    assert out_ts <= set(ts)
    assert len(out_ts) == len(out)


def test_invalid_shapes_rejected():
    w = _window()
    with pytest.raises(ValueError):
        build_features(np.column_stack([w, np.zeros(LOOKBACK_STEPS)]))  # (64, 7)
    with pytest.raises(ValueError):
        build_features(w[:20])  # (20, 6)
