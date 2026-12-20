
from __future__ import annotations

import inspect
from typing import Protocol

import numpy as np

from src.service.schemas import (
    IDX_CLOSE,
    IDX_HIGH,
    IDX_LOW,
    IDX_OPEN,
    IDX_RD,
    IDX_VOLUME,
)


class FeatureBuilder(Protocol):

    schema_version: str
    feature_names: tuple[str, ...]
    is_placeholder: bool

    def transform(self, window: np.ndarray,
                  window_end_ms: int | None = None) -> np.ndarray:
        ...


class PlaceholderFeatureBuilder:

    schema_version = "placeholder-fs-0"
    is_placeholder = True

    feature_names = (
        "ret_1", "ret_5", "ret_10", "ret_30", "ret_60",
        "vol_10", "vol_30", "hl_ratio_mean",
        "rd_delta_1", "rd_delta_10",
        "volume_z", "up_bar_share_30",
    )

    def transform(self, window: np.ndarray,
                  window_end_ms: int | None = None) -> np.ndarray:
        close = window[:, IDX_CLOSE]
        opn = window[:, IDX_OPEN]
        high = window[:, IDX_HIGH]
        low = window[:, IDX_LOW]
        rd = window[:, IDX_RD]
        vol = window[:, IDX_VOLUME]

        eps = 1e-12
        logc = np.log(np.clip(close, eps, None))

        def ret(k: int) -> float:
            if k >= len(logc):
                k = len(logc) - 1
            return float(logc[-1] - logc[-1 - k])

        rets = [ret(k) for k in (1, 5, 10, 30, 60)]

        dlog = np.diff(logc)

        def vol_std(k: int) -> float:
            seg = dlog[-k:] if k <= len(dlog) else dlog
            return float(np.std(seg)) if seg.size else 0.0

        vols = [vol_std(10), vol_std(30)]

        hl = float(np.mean((high - low) / np.clip(close, eps, None)))

        rd_delta_1 = float(rd[-1] - rd[-2]) if len(rd) >= 2 else 0.0
        rd_delta_10 = float(rd[-1] - rd[-11]) if len(rd) >= 11 else 0.0

        vmean = float(np.mean(vol))
        vstd = float(np.std(vol))
        volume_z = float((vol[-1] - vmean) / vstd) if vstd > eps else 0.0

        seg = slice(-30, None)
        up_share = float(np.mean(close[seg] > opn[seg]))

        feats = rets + vols + [hl, rd_delta_1, rd_delta_10, volume_z, up_share]
        arr = np.asarray(feats, dtype=np.float64)
        if arr.shape[0] != len(self.feature_names):
            raise RuntimeError(
                f"PlaceholderFeatureBuilder: {arr.shape[0]} значений при "
                f"{len(self.feature_names)} именах"
            )
        return arr

def load_shared_feature_builder() -> FeatureBuilder | None:

    try:
        from src.features import builder as ml_builder
    except Exception:
        return None

    factory = getattr(ml_builder, "build_feature_builder", None)
    if factory is None:
        return None

    try:
        b = factory()
    except TypeError:
        b = factory("manifests/feature-schema.json")

    try:
        accepts_ts = "ts_end_ms" in inspect.signature(b.transform).parameters
    except (TypeError, ValueError):
        accepts_ts = False

    class _Adapted:
        schema_version = getattr(b, "schema_version", "ml-fs-unknown")
        feature_names = tuple(getattr(b, "feature_names", ()))
        is_placeholder = False

        def transform(self, window: np.ndarray,
                      window_end_ms: int | None = None) -> np.ndarray:
            if accepts_ts:
                out = b.transform(window, ts_end_ms=window_end_ms)
            else:
                out = b.transform(window)
            return np.asarray(out, dtype=np.float64)

    return _Adapted()


def get_feature_builder() -> FeatureBuilder:
    shared = load_shared_feature_builder()
    if shared is not None:
        return shared
    return PlaceholderFeatureBuilder()
