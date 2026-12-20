"""DATA-02: загрузка 1m CSV (исходные файлы не изменяются).

Схема CSV (ТЗ): timestamp(Unix ms UTC), symbol, rd_value, open, high, low, close, volume[, signal_barrier]
- Колонка `symbol` переименовывается во `instrument` (внутренний ключ по docs/contracts.md).
- `signal_barrier` (если есть) КВАРАНТИНИРУЕТСЯ: по ТЗ запрещено использовать его как
  признак, цель, прокси-метку, вес, фильтр или отбор строк. Допустим только аудит.

Объединённый модуль (WS-0, 15.12): два API сосуществуют.
- `load_csv` / `load_dataset` + `LoadedData`/`LoadReport` — ML-пайплайн
  (train/evaluate/audit), signal_barrier в КВАРАНТИНЕ.
- `load_raw_csv` / `load_all_raw` — DATA-пайплайн (build_manifest/eda_plots/
  direction/validation), signal_barrier DROP (кроме audit-флага).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# --- ML-пайплайн (load_csv / load_dataset) ---
EXPECTED_COLUMNS = ["timestamp", "symbol", "rd_value", "open", "high", "low", "close", "volume"]
NUMERIC_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
BAR_INTERVAL_MS = 60_000


@dataclass
class LoadReport:
    path: str
    rows_total: int
    rows_clean: int
    duplicates_dropped: int
    nulls_dropped: int
    has_signal_barrier: bool
    instruments: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "rows_total": self.rows_total,
            "rows_clean": self.rows_clean,
            "duplicates_dropped": self.duplicates_dropped,
            "nulls_dropped": self.nulls_dropped,
            "has_signal_barrier": self.has_signal_barrier,
            "instruments": self.instruments,
        }


@dataclass
class LoadedData:
    """Чистые данные. `signal_barrier` отдельно — НЕ часть `df`."""

    df: pd.DataFrame
    signal_barrier: pd.DataFrame | None
    report: LoadReport


def load_csv(path: str | Path) -> LoadedData:
    """Загружает и чистит 1m CSV. Фатальные нарушения схемы — исключение."""
    path = Path(path)
    raw = pd.read_csv(path)
    rows_total = len(raw)

    missing = [c for c in EXPECTED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    has_sb = "signal_barrier" in raw.columns
    sb = None
    if has_sb:
        sb = raw[["symbol", "timestamp", "signal_barrier"]].copy()

    df = raw[EXPECTED_COLUMNS].copy()
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["symbol"] = df["symbol"].astype(str)

    n_nulls = int(df[NUMERIC_COLUMNS + ["timestamp"]].isna().sum().sum())
    df = df.dropna(subset=NUMERIC_COLUMNS + ["timestamp"])

    df["timestamp"] = df["timestamp"].astype("int64")
    df = df.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)

    n_dup = int(df.duplicated(subset=["symbol", "timestamp"]).sum())
    df = df.drop_duplicates(subset=["symbol", "timestamp"], keep="first").reset_index(drop=True)

    # внутренний ключ по контракту: instrument
    df = df.rename(columns={"symbol": "instrument"})

    report = LoadReport(
        path=str(path),
        rows_total=rows_total,
        rows_clean=len(df),
        duplicates_dropped=n_dup,
        nulls_dropped=n_nulls,
        has_signal_barrier=has_sb,
        instruments=sorted(df["instrument"].unique().tolist()),
    )
    return LoadedData(df=df, signal_barrier=sb, report=report)


def load_dataset(root: str | Path) -> LoadedData:
    """Загрузка пакета данных по общей структуре команды (DATA-01).

    root = data/raw/<dataset>/raw, внутри: marketscreener/<YYYY-MM-DD>/<SYMBOL>.csv
    (один файл = один инструмент на один день, 1m бары). Файлы не изменяются.
    Возвращает склеенный фрейм со всеми инструментами и днями; `signal_barrier`
    остаётся в карантине (отдельный фрейм, не часть df).
    """
    root = Path(root)
    files = sorted(root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files under {root}")

    frames = []
    sb_frames = []
    rows_total = 0
    for f in files:
        ld = load_csv(f)
        rows_total += ld.report.rows_total
        frames.append(ld.df)
        if ld.signal_barrier is not None:
            sb_frames.append(ld.signal_barrier.rename(columns={"symbol": "instrument"}))

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["instrument", "timestamp"], kind="mergesort").reset_index(drop=True)

    # дубликаты на стыке (один бар в двух файлах) — исключаются, фиксируются
    n_dup = int(df.duplicated(subset=["instrument", "timestamp"]).sum())
    df = df.drop_duplicates(subset=["instrument", "timestamp"], keep="first").reset_index(drop=True)

    sb = pd.concat(sb_frames, ignore_index=True) if sb_frames else None
    report = LoadReport(
        path=str(root),
        rows_total=rows_total,
        rows_clean=len(df),
        duplicates_dropped=n_dup,
        nulls_dropped=0,
        has_signal_barrier=sb is not None,
        instruments=sorted(df["instrument"].unique().tolist()),
    )
    return LoadedData(df=df, signal_barrier=sb, report=report)


# --- DATA-пайплайн (load_raw_csv / load_all_raw) ---
REQUIRED_BASE_COLS = {"timestamp", "rd_value", "open", "high", "low", "close", "volume"}
FORBIDDEN_COLS = {"signal_barrier"}


def load_raw_csv(file_path: Path, keep_forbidden_for_audit: bool = False) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    df = pd.read_csv(file_path)

    if "symbol" in df.columns and "instrument" not in df.columns:
        df = df.rename(columns={"symbol": "instrument"})

    if "instrument" not in df.columns:
        raise ValueError(f"В файле {file_path.name} отсутствует колонка 'instrument' или 'symbol'.")

    missing = REQUIRED_BASE_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"В файле {file_path.name} отсутствуют обязательные колонки: {sorted(missing)}"
        )

    if not keep_forbidden_for_audit:
        cols_to_drop = [c for c in FORBIDDEN_COLS if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

    df["instrument"] = df["instrument"].astype(str)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").astype("Int64")

    numeric_cols = ["rd_value", "open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_all_raw(
    raw_dir: Path = Path("data/raw"), keep_forbidden_for_audit: bool = False
) -> pd.DataFrame:
    csv_files = sorted(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"В директории {raw_dir} и подпапках не найдено CSV-файлов.")

    frames = []
    for path in csv_files:
        part = load_raw_csv(path, keep_forbidden_for_audit=keep_forbidden_for_audit)
        part["source_file"] = path.name
        frames.append(part)

    return pd.concat(frames, ignore_index=True)
