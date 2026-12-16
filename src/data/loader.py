from pathlib import Path
import pandas as pd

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
        raise ValueError(f"В файле {file_path.name} отсутствуют обязательные колонки: {sorted(missing)}")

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

def load_all_raw(raw_dir: Path = Path("data/raw"), keep_forbidden_for_audit: bool = False) -> pd.DataFrame:
    csv_files = sorted(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"В директории {raw_dir} и подпапках не найдено CSV-файлов.")

    frames = []
    for path in csv_files:
        part = load_raw_csv(path, keep_forbidden_for_audit=keep_forbidden_for_audit)
        part["source_file"] = path.name
        frames.append(part)

    return pd.concat(frames, ignore_index=True)
