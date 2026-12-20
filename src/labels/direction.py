"""DATA-04: генератор целевой переменной direction-state (часть 1).

Классы: SELL_HOLD = -1, NEUTRAL = 0, BUY_HOLD = +1.

Базовое правило (manifests/label-definition.json, версия 1.1.0):
для бара t с будущим окном t+1..t+H (H = horizon_bars):
  fwd_return = (close[t+H] - close[t]) / close[t]
  up_hits   = число шагов step=1..H, где close[t+step] > close[t]
  down_hits = число шагов step=1..H, где close[t+step] < close[t]
  fwd_return >= deadband  и up_hits   >= ceil(H * stability_ratio) -> BUY_HOLD
  fwd_return <= -deadband и down_hits >= ceil(H * stability_ratio) -> SELL_HOLD
  иначе NEUTRAL (короткое/неподтверждённое движение)

v1.1.0 (решение команды 12.12): правила разметки приведены к пайплайну DATA
(Ксения): deadband 0.0015; stability — «ориентация на конец» (close[t+step]
против стартового close[t]). label_available_timestamp = ts + (H+1)*60000
(закрытие бара t+H). gap_policy: окно должно быть непрерывной сеткой, иначе
label = NaN. signal_barrier НЕ используется.

Объединённый модуль (WS-0, 15.12): два API сосуществуют (логика меток IDENTICAL).
- `generate_direction_labels` — DATA-пайплайн (возвращает (df, stats), колонка
  `target` int8; `__main__` пишет data/processed/labels_direction_1m.parquet).
- `make_direction_labels` — ML-пайплайн (колонка `label` float64/NaN,
  LABEL_MODES v1.0.1/v1.1.0, horizon_bars, label_version).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import BAR_INTERVAL_MS, load_all_raw

# --- общие константы ---
STEP_MS = 60_000
DEFAULT_HORIZON = 10
DEFAULT_DEADBAND = 0.0015
DEFAULT_STABILITY = 0.60

HORIZON_BARS = 10
DEADBAND = 0.0015
STABILITY_RATIO = 0.6
LABEL_VERSION = "1.1.0"

LABELS = {"SELL_HOLD": -1, "NEUTRAL": 0, "BUY_HOLD": 1}

# Режимы разметки для A/B (решение команды 12.12: v1.1.0 = пайплайн DATA,
# v1.0.1 = наш исходный вариант — базлайн для сравнения на holdout).
LABEL_MODES = {
    "v1.0.1": {"deadband": 0.002, "stability_mode": "path", "label_version": "1.0.1"},
    "v1.1.0": {"deadband": 0.0015, "stability_mode": "endpoint", "label_version": "1.1.0"},
}
DEFAULT_LABEL_MODE = "v1.1.0"


# --- DATA-пайплайн (generate_direction_labels) ---
def generate_direction_labels(
    df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    deadband_pct: float = DEFAULT_DEADBAND,
    stability_ratio: float = DEFAULT_STABILITY,
) -> tuple[pd.DataFrame, dict]:
    if "signal_barrier" in df.columns:
        df = df.drop(columns=["signal_barrier"])

    work = (
        df[["instrument", "timestamp", "close"]]
        .dropna(subset=["instrument", "timestamp", "close"])
        .drop_duplicates(subset=["instrument", "timestamp"])
        .sort_values(["instrument", "timestamp"])
        .reset_index(drop=True)
    )

    total_input_rows = len(work)
    grp = work.groupby("instrument", sort=False)

    future_ts = grp["timestamp"].shift(-horizon)
    expected_delta = horizon * STEP_MS
    is_continuous = (future_ts - work["timestamp"]) == expected_delta

    future_close = grp["close"].shift(-horizon)
    fwd_return = (future_close - work["close"]) / work["close"]

    up_hits = np.zeros(len(work), dtype=np.int16)
    down_hits = np.zeros(len(work), dtype=np.int16)

    for step in range(1, horizon + 1):
        step_close = grp["close"].shift(-step)
        up_hits += (step_close > work["close"]).fillna(False).to_numpy(dtype=np.int16)
        down_hits += (step_close < work["close"]).fillna(False).to_numpy(dtype=np.int16)

    min_required_bars = int(np.ceil(horizon * stability_ratio))

    target = np.zeros(len(work), dtype=np.int8)
    buy_cond = (fwd_return >= deadband_pct) & (up_hits >= min_required_bars)
    sell_cond = (fwd_return <= -deadband_pct) & (down_hits >= min_required_bars)

    target[buy_cond.fillna(False).to_numpy()] = 1
    target[sell_cond.fillna(False).to_numpy()] = -1

    labels_df = pd.DataFrame(
        {
            "instrument": work["instrument"],
            "timestamp": work["timestamp"].astype("int64"),
            "label_available_timestamp": (work["timestamp"] + (horizon + 1) * STEP_MS).astype(
                "int64"
            ),
            "target": target,
        }
    )

    valid_mask = is_continuous.fillna(False) & np.isfinite(fwd_return)
    excluded_rows = int((~valid_mask).sum())
    labels_df = labels_df[valid_mask].reset_index(drop=True)

    counts = labels_df["target"].value_counts().to_dict()
    stats = {
        "total_input_rows": total_input_rows,
        "valid_labeled_rows": int(len(labels_df)),
        "excluded_rows_gaps_or_tail": excluded_rows,
        "class_counts": {
            "SELL_HOLD (-1)": int(counts.get(-1, 0)),
            "NEUTRAL (0)": int(counts.get(0, 0)),
            "BUY_HOLD (1)": int(counts.get(1, 0)),
        },
        "class_shares_pct": {
            "SELL_HOLD (-1)": round(counts.get(-1, 0) / max(len(labels_df), 1) * 100, 2),
            "NEUTRAL (0)": round(counts.get(0, 0) / max(len(labels_df), 1) * 100, 2),
            "BUY_HOLD (1)": round(counts.get(1, 0) / max(len(labels_df), 1) * 100, 2),
        },
    }
    return labels_df, stats


# --- ML-пайплайн (make_direction_labels) ---
def make_direction_labels(
    df: pd.DataFrame,
    horizon_bars: int = HORIZON_BARS,
    deadband: float = DEADBAND,
    stability_ratio: float = STABILITY_RATIO,
    stability_mode: str = "endpoint",
    label_version: str = LABEL_VERSION,
) -> pd.DataFrame:
    """df: чистый 1m фрейм (instrument, timestamp, close, ...). Возвращает метки.

    stability_mode: "endpoint" (v1.1.0) — close[t+step] против close[t];
    "path" (v1.0.1) — доля баров окна, чей знак 1m-движения совпадает со
    знаком net_move.
    """
    work = (
        df[["instrument", "timestamp", "close"]]
        .dropna(subset=["instrument", "timestamp", "close"])
        .drop_duplicates(subset=["instrument", "timestamp"])
        .sort_values(["instrument", "timestamp"], kind="mergesort")
        .reset_index(drop=True)
    )
    grp = work.groupby("instrument", sort=True)
    ts = work["timestamp"]
    close = work["close"]
    n = len(work)

    future_ts = grp["timestamp"].shift(-horizon_bars)
    is_continuous = (future_ts - ts) == horizon_bars * BAR_INTERVAL_MS
    future_close = grp["close"].shift(-horizon_bars)
    fwd_return = (future_close - close) / close

    min_required = int(np.ceil(horizon_bars * stability_ratio))
    target = np.zeros(n, dtype=np.float64)
    if stability_mode == "endpoint":
        up_hits = np.zeros(n, dtype=np.int16)
        down_hits = np.zeros(n, dtype=np.int16)
        for step in range(1, horizon_bars + 1):
            step_close = grp["close"].shift(-step)
            up_hits += (step_close > close).fillna(False).to_numpy(dtype=np.int16)
            down_hits += (step_close < close).fillna(False).to_numpy(dtype=np.int16)
        buy = (fwd_return >= deadband) & (up_hits >= min_required)
        sell = (fwd_return <= -deadband) & (down_hits >= min_required)
        target[buy.fillna(False).to_numpy()] = 1.0
        target[sell.fillna(False).to_numpy()] = -1.0
    elif stability_mode == "path":
        close_arr = close.to_numpy(dtype=float)
        move_sign = np.sign(np.diff(close_arr))
        au = np.concatenate([[0], np.cumsum((move_sign == 1).astype(np.int64))])
        ad = np.concatenate([[0], np.cumsum((move_sign == -1).astype(np.int64))])
        idx = np.arange(n - horizon_bars)
        rel = ((future_close.to_numpy() - close_arr) / close_arr)[: n - horizon_bars]
        cnt_up = au[idx + horizon_bars] - au[idx]
        cnt_dn = ad[idx + horizon_bars] - ad[idx]
        direction = np.sign(rel)
        stab = np.where(direction > 0, cnt_up, cnt_dn) / horizon_bars
        nz = idx[np.abs(rel) >= deadband]
        target[nz] = np.where(stab[nz] >= stability_ratio, direction[nz], 0.0)
    else:
        raise ValueError(f"unknown stability_mode: {stability_mode}")

    valid = (is_continuous.fillna(False) & np.isfinite(fwd_return)).to_numpy()
    label = np.where(valid, target, np.nan)
    available = ts + (horizon_bars + 1) * BAR_INTERVAL_MS
    available = np.where(valid, available.to_numpy(), np.nan)

    out = pd.DataFrame(
        {
            "instrument": work["instrument"],
            "timestamp": work["timestamp"].to_numpy(),
            "label": label,
            "label_available_timestamp": available,
            "horizon_bars": horizon_bars,
        }
    )
    out["label_version"] = label_version
    return out


if __name__ == "__main__":
    raw_dir = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
    out_dir = Path(os.getenv("PROCESSED_DATA_DIR", "data/processed"))
    raw_df = load_all_raw(raw_dir=raw_dir, keep_forbidden_for_audit=False)
    labels, summary = generate_direction_labels(raw_df)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "labels_direction_1m.parquet"
    labels.to_parquet(out_file, index=False)

    print("Разметка завершена. Статистика:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
