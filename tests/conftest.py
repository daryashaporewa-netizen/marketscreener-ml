"""Общие fixture'ы pytest: синтетические данные + обученная на них модель.

Fixtures (synthetic_1m.csv, windows.json) генерируются автоматически
при отсутствии — из чистого клона pytest работает без ручной подготовки.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.loader import load_csv
from src.data.validation import validate
from src.train import train_model

REPO = Path(__file__).parent.parent
DATA_CSV = REPO / "fixtures" / "data" / "synthetic_1m.csv"
WINDOWS_JSON = REPO / "fixtures" / "windows.json"
ARTIFACTS = REPO / "artifacts" / "test"
MODEL_OUT = ARTIFACTS / "model_direction.txt"


def _ensure_fixtures() -> None:
    """Generate synthetic fixtures if not present (idempotent)."""
    if DATA_CSV.exists() and WINDOWS_JSON.exists():
        return

    rng = np.random.default_rng(42)
    n_bars = 200
    ts_start = 1_700_000_000_000
    symbols = ["SYNTH-A", "SYNTH-B"]

    # Generate CSV
    DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = ["timestamp,symbol,rd_value,open,high,low,close,volume,signal_barrier"]
    for sym in symbols:
        close = 100.0
        for i in range(n_bars):
            ts = ts_start + i * 60_000
            ret = rng.normal(0, 0.0005)
            o = close
            c = close * (1 + ret)
            h = max(o, c) * (1 + abs(rng.normal(0, 0.0002)))
            l = min(o, c) * (1 - abs(rng.normal(0, 0.0002)))
            v = max(0, rng.lognormal(10, 0.3))
            rd = rng.normal(0, 0.01)
            sb = 1 if ret > 0 else -1
            rows.append(f"{ts},{sym},{rd:.6f},{o:.4f},{h:.4f},{l:.4f},{c:.4f},{v:.0f},{sb}")
            close = c
    DATA_CSV.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Generate windows.json (4 scenarios): [rd_value, open, high, low, close, volume]
    n = 64
    close_col = 100.0 * (1.0 + np.cumprod(rng.normal(0, 0.0003, n)))
    open_col = close_col * (1 + rng.normal(0, 0.0001, n))
    high_col = np.maximum(open_col, close_col) * (1 + abs(rng.normal(0, 0.0001, n)))
    low_col = np.minimum(open_col, close_col) * (1 - abs(rng.normal(0, 0.0001, n)))
    rd_col = rng.normal(0, 0.01, n)
    vol_col = rng.lognormal(10, 0.3, n)
    base_window = np.column_stack([rd_col, open_col, high_col, low_col, close_col, vol_col])

    # Tests access windows["windows"]["ready"]["features"], ["instrument"], ["window_end_timestamp"]
    # State machine (infer.py validate_window):
    #   1. shape (ndim!=2 or cols!=6) → INVALID_SHAPE
    #   2. rows < 64 → WARMUP
    #   3. !isfinite → INVALID_VALUES
    #   4. version mismatch → INVALID
    #   5. now - end > 900s → STALE
    #   6. now - end < 60s → UNCLOSED
    ts_end = ts_start + 63 * 60_000
    now_ms = ts_end + 60_000  # exactly 1 bar after window end → READY

    def _win(arr, sym="SYNTH-A", ts_end_override=None):
        return {
            "features": arr,
            "instrument": sym,
            "window_end_timestamp": ts_end if ts_end_override is None else ts_end_override,
        }

    # invalid_shape: 64 rows × 5 cols (wrong column count)
    invalid_shape_w = [row[:5] for row in base_window.tolist()]
    # invalid_values: 64×6 with null (→ NaN in numpy)
    invalid_values_w = base_window.tolist()
    invalid_values_w[10][4] = None
    # stale: window_end 16 min before now_ms (> 900s threshold)
    stale_ts = ts_end - 900_000
    # unclosed: window_end 30s before now_ms (< 60s bar interval)
    unclosed_ts = ts_end + 30_000

    windows = {
        "now_ms": now_ms,
        "windows": {
            "ready": _win(base_window.tolist()),
            "warmup": _win(base_window[:40].tolist()),
            "invalid_shape": _win(invalid_shape_w),
            "invalid_values": _win(invalid_values_w),
            "stale": _win(base_window.tolist(), ts_end_override=stale_ts),
            "unclosed": _win(base_window.tolist(), ts_end_override=unclosed_ts),
        },
    }
    WINDOWS_JSON.write_text(json.dumps(windows, indent=2), encoding="utf-8")
    print(f"Fixtures generated: {DATA_CSV.name}, {WINDOWS_JSON.name}")


_ensure_fixtures()


@pytest.fixture(scope="session")
def loaded():
    ld = load_csv(DATA_CSV)
    rep = validate(ld.df)
    assert rep.ok, rep.as_dict()
    return ld


@pytest.fixture(scope="session")
def windows():
    return json.loads(WINDOWS_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def model():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    m = train_model(str(DATA_CSV))
    m.booster_.save_model(str(MODEL_OUT))
    return m
