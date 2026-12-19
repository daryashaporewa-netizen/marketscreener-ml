"""ML-03: временное разбиение с purge/embargo.

Правила (критерий 2 ТЗ):
- разбиение хронологическое, внутри каждого инструмента;
- защитный интервал (embargo) >= горизонта меток + 1 бар запаса (v1.1.0):
  строки у границ, чей label_available_timestamp пересекает границу,
  исключаются; с embargo = H+1 метки train/val строго известны ДО начала
  следующего сегмента (доступность метки = закрытие бара t+H = ts+(H+1)*60000);
- финальная выборка (test) используется только для оценки;
- fit преобразований — только на train (в нашем стеке нормализации нет,
  но правило фиксируется в configs/training.yaml).
"""

from __future__ import annotations

import pandas as pd

from src.labels.direction import HORIZON_BARS


def time_split(
    df: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    embargo_bars: int = HORIZON_BARS + 1,
) -> dict[str, pd.DataFrame]:
    """df: фрейм с (instrument, timestamp, ...). Возвращает train/val/test."""
    if embargo_bars < HORIZON_BARS:
        raise ValueError(f"embargo_bars ({embargo_bars}) must be >= label horizon ({HORIZON_BARS})")
    parts: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}
    for sym, g in df.groupby("instrument", sort=True):
        g = g.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        n = len(g)
        i_train = int(n * train_frac)
        i_val = int(n * (train_frac + val_frac))
        parts["train"].append(g.iloc[: i_train - embargo_bars])
        parts["val"].append(g.iloc[i_train : i_val - embargo_bars])
        parts["test"].append(g.iloc[i_val:])
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
