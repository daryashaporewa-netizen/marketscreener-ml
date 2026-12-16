import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.loader import load_all_raw

STEP_MS = 60_000
DEFAULT_HORIZON = 10
DEFAULT_DEADBAND = 0.0015
DEFAULT_STABILITY = 0.60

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

    labels_df = pd.DataFrame({
        "instrument": work["instrument"],
        "timestamp": work["timestamp"].astype("int64"),
        "label_available_timestamp": (work["timestamp"] + (horizon + 1) * STEP_MS).astype("int64"),
        "target": target,
    })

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
