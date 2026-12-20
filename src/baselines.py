"""ML-04: baseline-методы (критерий 3 ТЗ: сравнение с базовыми методами).

Оба baseline работают на тех же допустимых примерах, что и ML, и настраиваются
только на train/validation (никогда на test).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEADBAND = 0.0015  # v1.1.0: согласовано с label-definition.json (пайплайн DATA)
STAB_THRESHOLD = 0.3


def majority_baseline(train: pd.DataFrame) -> np.ndarray:
    """Предсказание наиболее частого класса (по train)."""
    counts = train["label"].value_counts()
    majority = int(counts.index[0])
    return np.full(len(train), majority, dtype=int)


def rule_based_predict(feats: pd.DataFrame) -> np.ndarray:
    """Прозрачные причинные правила: знак ret_10 + deadband + устойчивость тренда.

    Пороги подобраны на train/val (configs/training.yaml), не на test.
    """
    ret = feats["ret_10"].to_numpy()
    stab = feats["trend_sign_10"].to_numpy()
    y = np.zeros(len(ret), dtype=int)
    y[(ret > DEADBAND) & (stab > STAB_THRESHOLD)] = 2  # BUY_HOLD
    y[(ret < -DEADBAND) & (stab < -STAB_THRESHOLD)] = 0  # SELL_HOLD
    return y
