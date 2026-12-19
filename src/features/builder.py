"""ML-02: причинный (causal) feature builder — единый для обучения и инференса.

Контракт (docs/contracts.md, API-01): окно = последние 64 бара, 6 колонок в
фиксированном порядке [rd_value, open, high, low, close, volume], строки от
старых к новым, последняя строка = текущий бар t.

Каждый признак вычисляется ТОЛЬКО из данных до и включая бар t (causal).
`build_features(window)` — единственный источник истины: используется и online
(src/infer.py), и offline (build_features_df), поэтому train == inference по
конструкции; эквивалентность проверяется тестами (tests/test_features.py).

v1.0.1 (по EDA DATA, 12.12): offline-строки, чьё 64-баровое окно задевает
разрыв сетки (переход > 60000 мс), исключаются — разорванные окна в обучение
не идут (в инференсе такие окна — диагностический INVALID/GAP). Формулы
признаков (feature-schema) не менялись.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.data.loader import BAR_INTERVAL_MS

LOOKBACK_STEPS = 64
FEATURE_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
FEATURE_VERSION = "1.0.1"

_EPS = 1e-12

# Extended-признаки (v1.1.0, 13.12, по val-батчу 2×2): 7 window (нужны полные
# 64 бара) + 3 time (нужен timestamp бара t). Все causal, вписываются в окно [64].
WINDOW_EXTENDED = [
    "rd_z_64",
    "rd_sign",
    "ret_30",
    "ret_60",
    "dist_high_64",
    "dist_low_64",
    "vol_std_64",
]
TIME_EXTENDED = ["hour_sin", "hour_cos", "dow"]
# E1 (16.12, external model consultation): additional features targeting
# label mechanics and RD-jump risk.
EXTRA_EXTENDED = [
    "efficiency_ratio_10",
    "zero_vol_share_10",
    "minutes_from_4h_utc",
    "rd_jump_flag",
]

# 6 RD-признаков (rd_value): 4 base + 2 window. WS-2 (A/B «RD удалить/лаг»):
# rd_mode="off" исключает весь набор; "lag1" считает его из rd[t-1].
RD_FEATURES = ["rd_change_1", "rd_change_5", "rd_mean_10", "rd_std_10", "rd_z_64", "rd_sign"]
# WS-2 (Вариант Г, 16.12): lag-робастные RD-признаки (слабо зависят от лага rd)
# vs lag-чувствительные (сильно зависят). "robust" оставляет только робастные.
RD_LAG_ROBUST = ["rd_z_64", "rd_sign"]
RD_LAG_SENSITIVE = ["rd_change_1", "rd_change_5", "rd_mean_10", "rd_std_10"]


def _ret(close: np.ndarray, k: int) -> float:
    return float(close[-1] / close[-1 - k] - 1.0)


def _lag1(x: np.ndarray) -> np.ndarray:
    """Сдвиг ряда на 1 бар назад: out[i] = x[i-1]; первый бар остаётся (нет предыдущего).

    WS-2 (rd_mode="lag1"): имитация неизвестной задержки rd_value — модель видит
    rd как на бар t-1, а не t. Применяется к rd-компоненте окна/ряда.
    """
    out = np.empty_like(x)
    out[0] = x[0]
    out[1:] = x[:-1]
    return out


def build_features(
    window: np.ndarray,
    ts_end_ms: int | None = None,
    rd_mode: str = "on",
    extra: bool = False,
) -> dict[str, float]:
    """window: (n, 6), n >= 21, порядок колонок FEATURE_COLUMNS, old -> new.

    Возвращает 33 признака: 23 base + 7 window + 3 time.
    При extra=True добавляет 4 признака E1 (efficiency_ratio_10, zero_vol_share_10,
    minutes_from_4h_utc, rd_jump_flag) → 37 признаков.
    - 7 window-признаков (WINDOW_EXTENDED) — только при n >= 64 бара, иначе NaN;
    - 3 time-признака (TIME_EXTENDED) — только при ts_end_ms != None, иначе NaN.
    ts_end_ms = timestamp последнего бара окна (бар t), мс.
    rd_mode (WS-2): "on" (default, rd[t]), "lag1" (rd[t-1] — сдвиг rd на 1 бар).
    """
    w = np.asarray(window, dtype=float)
    if w.ndim != 2 or w.shape[1] != 6:
        raise ValueError(f"window must be (n, 6), got {w.shape}")
    if w.shape[0] < 21:
        raise ValueError(f"need at least 21 bars, got {w.shape[0]}")

    rd, open_, high, low, close, volume = (w[:, i] for i in range(6))
    if rd_mode == "lag1":
        rd = _lag1(rd)
    rets = np.diff(close) / np.maximum(close[:-1], _EPS)
    log_vol = np.log1p(np.maximum(volume, 0.0))

    f: dict[str, float] = {}
    f["ret_1"] = _ret(close, 1)
    f["ret_5"] = _ret(close, 5)
    f["ret_10"] = _ret(close, 10)
    f["ret_20"] = _ret(close, 20)
    f["ret_mean_10"] = float(np.mean(rets[-10:]))
    f["ret_std_10"] = float(np.std(rets[-10:]))
    f["ret_mean_20"] = float(np.mean(rets[-20:]))
    f["ret_std_20"] = float(np.std(rets[-20:]))
    f["sma_ratio_10_20"] = float(np.mean(close[-10:]) / np.mean(close[-20:]) - 1.0)
    f["trend_sign_10"] = float(np.mean(np.sign(rets[-10:])))
    f["dist_high_20"] = float(close[-1] / max(np.max(high[-20:]), _EPS) - 1.0)
    f["dist_low_20"] = float(close[-1] / max(np.min(low[-20:]), _EPS) - 1.0)
    f["range_hl_1"] = float((high[-1] - low[-1]) / max(close[-1], _EPS))
    f["range_hl_mean_10"] = float(np.mean((high[-10:] - low[-10:]) / np.maximum(close[-10:], _EPS)))
    f["close_pos_1"] = float((close[-1] - low[-1]) / max(high[-1] - low[-1], _EPS))
    f["vol_mean_10"] = float(np.mean(log_vol[-10:]))
    f["vol_mean_20"] = float(np.mean(log_vol[-20:]))
    f["vol_ratio_10_20"] = float(np.mean(log_vol[-10:]) / max(np.mean(log_vol[-20:]), _EPS))
    f["vol_z_10"] = float((log_vol[-1] - np.mean(log_vol[-10:])) / max(np.std(log_vol[-10:]), _EPS))
    f["rd_change_1"] = float(rd[-1] - rd[-2])
    f["rd_change_5"] = float(rd[-1] - rd[-6])
    f["rd_mean_10"] = float(np.mean(rd[-10:]))
    f["rd_std_10"] = float(np.std(rd[-10:]))

    # 7 window-признаков: только при полном 64-баровом окне (иначе NaN)
    if w.shape[0] >= LOOKBACK_STEPS:
        rd64 = rd[-LOOKBACK_STEPS:]
        high64 = high[-LOOKBACK_STEPS:]
        low64 = low[-LOOKBACK_STEPS:]
        close64 = close[-LOOKBACK_STEPS:]
        rets64 = np.diff(close64) / np.maximum(close64[:-1], _EPS)  # (63,)
        f["rd_z_64"] = float((rd64[-1] - np.mean(rd64)) / max(np.std(rd64), _EPS))
        f["rd_sign"] = float(np.sign(rd64[-1]))
        f["ret_30"] = float(close64[-1] / close64[-31] - 1.0)
        f["ret_60"] = float(close64[-1] / close64[-61] - 1.0)
        f["dist_high_64"] = float(close64[-1] / max(np.max(high64), _EPS) - 1.0)
        f["dist_low_64"] = float(close64[-1] / max(np.min(low64), _EPS) - 1.0)
        f["vol_std_64"] = float(np.std(rets64))
    else:
        for k in WINDOW_EXTENDED:
            f[k] = float("nan")

    # 3 time-признака: только при заданном timestamp бара t (иначе NaN)
    if ts_end_ms is not None:
        mod = (int(ts_end_ms) // 60000) % 1440
        f["hour_sin"] = float(np.sin(2 * np.pi * mod / 1440))
        f["hour_cos"] = float(np.cos(2 * np.pi * mod / 1440))
        f["dow"] = float((int(ts_end_ms) // 86400000) % 7)
    else:
        for k in TIME_EXTENDED:
            f[k] = float("nan")

    # E1 extra features (only when extra=True)
    if extra:
        if ts_end_ms is not None:
            minutes = (int(ts_end_ms) // 60000) % 1440
            dist_4h = min(minutes % 240, 240 - (minutes % 240))
            f["minutes_from_4h_utc"] = float(dist_4h)
        else:
            f["minutes_from_4h_utc"] = float("nan")

        if w.shape[0] >= 11:
            net_move = abs(close[-1] - close[-11])
            path_len = float(np.sum(np.abs(np.diff(close[-11:]))))
            f["efficiency_ratio_10"] = float(net_move / max(path_len, _EPS))
            f["zero_vol_share_10"] = float(np.mean(volume[-10:] == 0))
        else:
            f["efficiency_ratio_10"] = float("nan")
            f["zero_vol_share_10"] = float("nan")

        rd_diffs = np.abs(np.diff(rd))
        if len(rd_diffs) >= 20:
            q99 = np.quantile(rd_diffs, 0.99)
            f["rd_jump_flag"] = float(1.0 if rd_diffs[-1] > q99 else 0.0)
        else:
            f["rd_jump_flag"] = float("nan")

    return f


FEATURE_NAMES = [
    "ret_1",
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_mean_10",
    "ret_std_10",
    "ret_mean_20",
    "ret_std_20",
    "sma_ratio_10_20",
    "trend_sign_10",
    "dist_high_20",
    "dist_low_20",
    "range_hl_1",
    "range_hl_mean_10",
    "close_pos_1",
    "vol_mean_10",
    "vol_mean_20",
    "vol_ratio_10_20",
    "vol_z_10",
    "rd_change_1",
    "rd_change_5",
    "rd_mean_10",
    "rd_std_10",
]

# Полный набор (33): base (23) + window (7) + time (3). Используется, когда
# features.extended = "window" (30) или "full" (33).
# Порядок = computation order (как в build_features), НЕ sorted:
# model.feature_names_in_ = этот порядок (обучение), builder должен совпадать.
ALL_FEATURE_NAMES = FEATURE_NAMES + WINDOW_EXTENDED + TIME_EXTENDED
# E1 (16.12): полный набор с дополнительными признаками (37): 33 + 4 extra.
ALL_FEATURE_NAMES_E1 = ALL_FEATURE_NAMES + EXTRA_EXTENDED


def active_feature_names(extended: str, rd_mode: str = "on") -> list[str]:
    """Набор признаков по config features.extended: none|window|full.

    rd_mode (WS-2, A/B по rd_value): "on" (default, все 6 RD-признаков),
    "off" (исключить 6 RD-признаков из набора), "lag1" (набор как on, значения
    RD считаются из rd[t-1] в build_features/build_features_df),
    "robust" (Вариант Г, 16.12: оставить только lag-робастные rd_z_64/rd_sign,
    исключить 4 lag-чувствительных → 29 feat при extended=full).
    """
    if extended == "none":
        names = list(FEATURE_NAMES)
    elif extended == "window":
        names = list(FEATURE_NAMES + WINDOW_EXTENDED)
    elif extended == "full":
        names = list(ALL_FEATURE_NAMES)
    else:
        raise ValueError(f"features.extended must be none|window|full, got {extended!r}")
    if rd_mode == "off":
        names = [n for n in names if n not in RD_FEATURES]
    elif rd_mode == "robust":
        names = [n for n in names if n not in RD_LAG_SENSITIVE]
    return names


def build_features_df(df: pd.DataFrame, rd_mode: str = "on", extra: bool = False) -> pd.DataFrame:
    """Офлайн-построение: те же формулы, что build_features на оконце до бара t.

    rd_mode (WS-2): "lag1" — rd-компоненту ряда сдвигаем на 1 бар (rd[t-1]) на
    уровне всего ряда инструмента, поэтому и короткие окна, и векторизованная
    часть используют один и тот же сдвинутый rd (parity с build_features).
    extra (E1, 16.12): добавить 4 признака (efficiency_ratio_10, zero_vol_share_10,
    minutes_from_4h_utc, rd_jump_flag) → 37 признаков вместо 33.

    v1.0.1 (по EDA DATA, 12.12): строки, чьё 64-баровое окно задевает разрыв
    сетки (переход > 60000 мс), исключаются — разорванные окна в обучение не
    идут. В инференсе такие окна — диагностический INVALID/GAP.

    Реализация: векторизованная (sliding_window_view, те же numpy-операции, что
    в build_features — parity 1e-12, тест test_features.py); короткие окна
    первых 43 баров (длина 21..64) — референсный построчный вызов build_features.
    """
    frames = []
    for sym, g in df.groupby("instrument", sort=True):
        g = g.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        if rd_mode == "lag1":
            g = g.copy()
            g["rd_value"] = _lag1(g["rd_value"].to_numpy(dtype=float))
        n = len(g)
        if n < 21:
            continue
        ts = g["timestamp"].to_numpy()
        rd = g["rd_value"].to_numpy(dtype=float)
        high = g["high"].to_numpy(dtype=float)
        low = g["low"].to_numpy(dtype=float)
        close = g["close"].to_numpy(dtype=float)
        volume = g["volume"].to_numpy(dtype=float)
        gap = np.diff(ts) > BAR_INTERVAL_MS
        gap_prefix = np.concatenate([[0], np.cumsum(gap)])

        recs: list[dict[str, float]] = []
        stamps: list[int] = []
        # короткие окна: t = 20..62 (окно короче 64 баров) — референсный цикл
        for t in range(20, min(LOOKBACK_STEPS - 1, n)):
            start = max(0, t + 1 - LOOKBACK_STEPS)
            if gap_prefix[t] - gap_prefix[start] > 0:
                continue  # окно start..t задевает разрыв — строку отбрасываем
            window = g.loc[start:t, FEATURE_COLUMNS].to_numpy(dtype=float)
            recs.append(build_features(window, ts_end_ms=int(ts[t]), rd_mode=rd_mode, extra=extra))
            stamps.append(int(ts[t]))

        # полная векторизация: t = 63..n-1, окно ровно 64 бара
        if n >= LOOKBACK_STEPS:
            cw = sliding_window_view(close, LOOKBACK_STEPS)  # (n-63, 64), строка r = бар r+63
            hw = sliding_window_view(high, LOOKBACK_STEPS)
            lw = sliding_window_view(low, LOOKBACK_STEPS)
            rw = sliding_window_view(rd, LOOKBACK_STEPS)
            rets = np.diff(close) / np.maximum(close[:-1], _EPS)  # (n-1,)
            rets10 = sliding_window_view(rets, 10)[53:]  # (n-63, 10): rets[t-10..t-1]
            rets20 = sliding_window_view(rets, 20)[43:]  # (n-63, 20): rets[t-20..t-1]
            rets63 = sliding_window_view(rets, 63)  # (n-63, 63): rets[t-63..t-1]
            lvw = sliding_window_view(np.log1p(np.maximum(volume, 0.0)), LOOKBACK_STEPS)

            bar_t = np.arange(LOOKBACK_STEPS - 1, n)
            gap_in_window = gap_prefix[bar_t] - gap_prefix[bar_t + 1 - LOOKBACK_STEPS]
            valid = gap_in_window == 0
            if not valid.all():
                cw, hw, lw, rw, lvw = cw[valid], hw[valid], lw[valid], rw[valid], lvw[valid]
                rets10, rets20, rets63 = rets10[valid], rets20[valid], rets63[valid]
                bar_t = bar_t[valid]

            vol_mean_10 = lvw[:, -10:].mean(axis=1)
            vol_mean_20 = lvw[:, -20:].mean(axis=1)
            sma10 = cw[:, -10:].mean(axis=1)
            sma20 = cw[:, -20:].mean(axis=1)
            dist_hi = np.maximum(hw[:, -20:].max(axis=1), _EPS)
            dist_lo = np.maximum(lw[:, -20:].min(axis=1), _EPS)
            range1 = (hw[:, -1] - lw[:, -1]) / np.maximum(cw[:, -1], _EPS)
            range10 = (hw[:, -10:] - lw[:, -10:]) / np.maximum(cw[:, -10:], _EPS)
            pos1 = (cw[:, -1] - lw[:, -1]) / np.maximum(hw[:, -1] - lw[:, -1], _EPS)
            volz = (lvw[:, -1] - vol_mean_10) / np.maximum(lvw[:, -10:].std(axis=1), _EPS)
            feats = {
                "ret_1": cw[:, -1] / cw[:, -2] - 1.0,
                "ret_5": cw[:, -1] / cw[:, -6] - 1.0,
                "ret_10": cw[:, -1] / cw[:, -11] - 1.0,
                "ret_20": cw[:, -1] / cw[:, -21] - 1.0,
                "ret_mean_10": rets10.mean(axis=1),
                "ret_std_10": rets10.std(axis=1),
                "ret_mean_20": rets20.mean(axis=1),
                "ret_std_20": rets20.std(axis=1),
                "sma_ratio_10_20": sma10 / sma20 - 1.0,
                "trend_sign_10": np.sign(rets10).mean(axis=1),
                "dist_high_20": cw[:, -1] / dist_hi - 1.0,
                "dist_low_20": cw[:, -1] / dist_lo - 1.0,
                "range_hl_1": range1,
                "range_hl_mean_10": range10.mean(axis=1),
                "close_pos_1": pos1,
                "vol_mean_10": vol_mean_10,
                "vol_mean_20": vol_mean_20,
                "vol_ratio_10_20": vol_mean_10 / np.maximum(vol_mean_20, _EPS),
                "vol_z_10": volz,
                "rd_change_1": rw[:, -1] - rw[:, -2],
                "rd_change_5": rw[:, -1] - rw[:, -6],
                "rd_mean_10": rw[:, -10:].mean(axis=1),
                "rd_std_10": rw[:, -10:].std(axis=1),
            }
            # 7 window-признаков (64-баровое окно, строка r = бар r+63)
            rd_mean64 = rw.mean(axis=1)
            rd_std64 = rw.std(axis=1)
            feats["rd_z_64"] = (rw[:, -1] - rd_mean64) / np.maximum(rd_std64, _EPS)
            feats["rd_sign"] = np.sign(rw[:, -1])
            feats["ret_30"] = cw[:, -1] / cw[:, -31] - 1.0
            feats["ret_60"] = cw[:, -1] / cw[:, -61] - 1.0
            feats["dist_high_64"] = cw[:, -1] / np.maximum(hw.max(axis=1), _EPS) - 1.0
            feats["dist_low_64"] = cw[:, -1] / np.maximum(lw.min(axis=1), _EPS) - 1.0
            feats["vol_std_64"] = rets63.std(axis=1)
            # 3 time-признака (timestamp бара t = ts[bar_t])
            mod = (ts[bar_t] // 60000) % 1440
            feats["hour_sin"] = np.sin(2 * np.pi * mod / 1440)
            feats["hour_cos"] = np.cos(2 * np.pi * mod / 1440)
            feats["dow"] = ((ts[bar_t] // 86400000) % 7).astype("float64")
            # E1 extra features (vectorized) — computed on full arrays, then filtered by valid
            if extra:
                # minutes_from_4h_utc (uses bar_t, already filtered)
                dist_4h = np.minimum(mod % 240, 240 - (mod % 240))
                feats["minutes_from_4h_utc"] = dist_4h.astype("float64")
                # efficiency_ratio_10: compute on full arrays, then filter
                close11_full = sliding_window_view(close, 11)[53:]  # (n-63, 11)
                net_move_full = np.abs(close11_full[:, -1] - close11_full[:, 0])
                path_len_full = np.sum(np.abs(np.diff(close11_full, axis=1)), axis=1)
                eff_full = net_move_full / np.maximum(path_len_full, _EPS)
                feats["efficiency_ratio_10"] = eff_full[valid] if not valid.all() else eff_full
                # zero_vol_share_10: compute on full arrays, then filter
                vol10_full = sliding_window_view(volume, 10)[54:]  # (n-63, 10)
                zv_full = (vol10_full == 0).mean(axis=1)
                feats["zero_vol_share_10"] = zv_full[valid] if not valid.all() else zv_full
                # rd_jump_flag: uses rw (already filtered)
                rd_diffs = np.abs(np.diff(rw, axis=1))  # (n-63, 63)
                q99 = np.quantile(rd_diffs, 0.99, axis=1)
                feats["rd_jump_flag"] = (rd_diffs[:, -1] > q99).astype("float64")
            feat_names = ALL_FEATURE_NAMES_E1 if extra else ALL_FEATURE_NAMES
            part_v = pd.DataFrame(feats)
            part_v.insert(0, "timestamp", ts[bar_t])
            part_v.insert(0, "instrument", sym)
            if recs:
                recs_df = pd.DataFrame(recs)[feat_names]
                recs_df.insert(0, "timestamp", stamps)
                recs_df.insert(0, "instrument", sym)
                part = pd.concat([recs_df, part_v], ignore_index=True)
            else:
                part = part_v
            part = part[["instrument", "timestamp"] + feat_names]
        else:
            feat_names = ALL_FEATURE_NAMES_E1 if extra else ALL_FEATURE_NAMES
            part = pd.DataFrame(recs) if recs else pd.DataFrame(columns=feat_names)
            part.insert(0, "instrument", sym)
            part.insert(1, "timestamp", stamps)
            part = part[["instrument", "timestamp"] + feat_names]
        frames.append(part)
    frames = [f for f in frames if len(f)]
    out = pd.concat(frames, ignore_index=True)
    feat_names = ALL_FEATURE_NAMES_E1 if extra else ALL_FEATURE_NAMES
    out[feat_names] = out[feat_names].astype("float64")
    out["feature_version"] = FEATURE_VERSION
    return out


class DirectionFeatureBuilder:
    """ML-07: feature builder для сервиса API (инференс).

    Интерфейс, ожидаемый сервисом (src/service/feature_builder.py, PR #43):
    - schema_version: str
    - feature_names: tuple[str, ...]
    - is_placeholder: bool
    - transform(window: np.ndarray) -> np.ndarray  # (64, 6) -> (n_features,)

    Causal: только данные до и включая бар t. Time-признаки (hour_sin/cos, dow)
    = NaN при ts_end_ms=None (сервис не передаёт timestamp — LightGBM
    обрабатывает NaN, модель деградирует до C4-уровня).
    """

    def __init__(self, rd_mode: str = "on", extended: str = "full") -> None:
        self.schema_version = FEATURE_VERSION
        self.is_placeholder = False
        self._rd_mode = rd_mode
        self._extended = extended
        self.feature_names: tuple[str, ...] = tuple(active_feature_names(extended, rd_mode))

    def transform(self, window: np.ndarray, ts_end_ms: int | None = None) -> np.ndarray:
        """(64, 6) -> (n_features,). Causal, только бары <= t."""
        feats = build_features(window, ts_end_ms=ts_end_ms, rd_mode=self._rd_mode)
        return np.array([feats[name] for name in self.feature_names], dtype=np.float64)


def build_feature_builder(rd_mode: str = "on", extended: str = "full") -> DirectionFeatureBuilder:
    """ML-07: фабрика feature builder для сервиса API.

    Сервис (src/service/feature_builder.py, PR #43) вызывает:
        from src.features.builder import build_feature_builder
        b = build_feature_builder()
        feats = b.transform(window)  # (64, 6) -> (33,)
    """
    return DirectionFeatureBuilder(rd_mode=rd_mode, extended=extended)
