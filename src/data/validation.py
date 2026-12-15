from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.loader import load_all_raw

EXPECTED_STEP_MS = 60_000

def run_data_audit(df: pd.DataFrame) -> dict:
    total_rows = len(df)
    instruments = sorted(df["instrument"].unique().tolist())

    has_signal_barrier = "signal_barrier" in df.columns
    sb_non_null = int(df["signal_barrier"].notna().sum()) if has_signal_barrier else 0

    dup_count = int(df.duplicated(subset=["instrument", "timestamp"]).sum())

    work_cols = ["timestamp", "rd_value", "open", "high", "low", "close", "volume"]
    nan_counts = {col: int(df[col].isna().sum()) for col in work_cols}

    float_cols = ["rd_value", "open", "high", "low", "close", "volume"]
    inf_counts = {
        col: int(np.isinf(df[col].to_numpy(dtype=float, na_value=np.nan)).sum())
        for col in float_cols
    }

    is_sorted_by_key = True
    for _, grp in df.groupby("instrument", sort=False):
        if not grp["timestamp"].is_monotonic_increasing:
            is_sorted_by_key = False
            break

    df_clean = (
        df.dropna(subset=["timestamp"])
        .drop_duplicates(subset=["instrument", "timestamp"])
        .sort_values(["instrument", "timestamp"])
        .reset_index(drop=True)
    )
    df_clean["delta_ms"] = df_clean.groupby("instrument")["timestamp"].diff()
    gaps = df_clean[df_clean["delta_ms"] > EXPECTED_STEP_MS].copy()
    gaps["missing_minutes"] = ((gaps["delta_ms"] - EXPECTED_STEP_MS) // EXPECTED_STEP_MS).astype(int)

    large_gaps = []
    for _, row in gaps[gaps["missing_minutes"] >= 60].iterrows():
        gap_end = datetime.fromtimestamp(int(row["timestamp"]) / 1000, tz=timezone.utc).isoformat()
        gap_start = datetime.fromtimestamp(
            int(row["timestamp"] - row["delta_ms"]) / 1000, tz=timezone.utc
        ).isoformat()
        large_gaps.append({
            "instrument": row["instrument"],
            "from_utc": gap_start,
            "to_utc": gap_end,
            "missing_minutes": int(row["missing_minutes"]),
        })

    ohlc_violations = {
        "high_lt_low": int((df["high"] < df["low"]).sum()),
        "high_lt_open_or_close": int(((df["high"] < df["open"]) | (df["high"] < df["close"])).sum()),
        "low_gt_open_or_close": int(((df["low"] > df["open"]) | (df["low"] > df["close"])).sum()),
        "non_positive_price": int(((df["open"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)).sum()),
        "negative_volume": int((df["volume"] < 0).sum()),
        "zero_volume_bars": int((df["volume"] == 0).sum()),
    }

    rd_missing_rate = float(df["rd_value"].isna().mean())

    min_ts = int(df_clean["timestamp"].min())
    max_ts = int(df_clean["timestamp"].max())

    return {
        "total_rows": total_rows,
        "instruments": instruments,
        "period_start_utc": datetime.fromtimestamp(min_ts / 1000, tz=timezone.utc).isoformat(),
        "period_end_utc": datetime.fromtimestamp(max_ts / 1000, tz=timezone.utc).isoformat(),
        "is_sorted_by_key": is_sorted_by_key,
        "duplicate_keys": dup_count,
        "nan_counts": nan_counts,
        "inf_counts": inf_counts,
        "total_gaps_gt_1m": int(len(gaps)),
        "total_missing_minutes": int(gaps["missing_minutes"].sum()) if len(gaps) > 0 else 0,
        "large_gaps_ge_1h": large_gaps,
        "ohlc_violations": ohlc_violations,
        "rd_value_missing_rate": rd_missing_rate,
        "signal_barrier_present": has_signal_barrier,
        "signal_barrier_non_null": sb_non_null,
    }

def save_audit_markdown(stats: dict, output_path: Path = Path("reports/data-audit.md")) -> None:
    lines = [
        "# Отчёт по аудиту качества данных (DATA-02)",
        "",
        "## 1. Общая характеристика выборки",
        f"- **Общее число записей:** {stats['total_rows']}",
        f"- **Количество инструментов (`instrument`):** {len(stats['instruments'])} ({', '.join(stats['instruments'])})",
        f"- **Период (UTC):** `{stats['period_start_utc']}` — `{stats['period_end_utc']}`",
        f"- **Исходная сортировка по `(instrument, timestamp)`:** {'соблюдена' if stats['is_sorted_by_key'] else 'нарушена (требуется сортировка при загрузке)'}",
        "",
        "## 2. Целостность ключей и пропуски значений (`NaN` / `Inf`)",
        f"- **Дубликаты ключа `(instrument, timestamp)`:** {stats['duplicate_keys']}",
        f"- **Пропуски (`NaN`) по колонкам:** `{stats['nan_counts']}`",
        f"- **Бесконечности (`Inf`) по колонкам:** `{stats['inf_counts']}`",
        "",
        "## 3. Проверка корректности OHLCV",
        f"- `high < low`: {stats['ohlc_violations']['high_lt_low']}",
        f"- `high < max(open, close)`: {stats['ohlc_violations']['high_lt_open_or_close']}",
        f"- `low > min(open, close)`: {stats['ohlc_violations']['low_gt_open_or_close']}",
        f"- Неположительные цены (`<= 0`): {stats['ohlc_violations']['non_positive_price']}",
        f"- Отрицательный объём (`volume < 0`): {stats['ohlc_violations']['negative_volume']}",
        f"- Бары с нулевым объёмом (`volume == 0`): {stats['ohlc_violations']['zero_volume_bars']}",
        "",
        "## 4. Временная непрерывность и разрывы (`gaps`)",
        f"- **Всего разрывов (`delta > 60 000 ms`):** {stats['total_gaps_gt_1m']}",
        f"- **Суммарно пропущенных минутных баров:** {stats['total_missing_minutes']}",
        "- **Правило обработки:** искусственные свечи не генерируются; окна, пересекающие разрыв, помечаются как невалидные и исключаются из разметки.",
        "",
    ]

    if stats["large_gaps_ge_1h"]:
        lines.append("### Крупные разрывы (>= 1 часа)")
        for g in stats["large_gaps_ge_1h"]:
            lines.append(
                f"- `{g['instrument']}`: с `{g['from_utc']}` по `{g['to_utc']}` (пропущено {g['missing_minutes']} мин.)"
            )
        lines.append("")

    lines.extend([
        "## 5. Доступность индикаторов и исключение утечек",
        f"- **Индикатор `rd_value`:** доля пропусков = `{stats['rd_value_missing_rate']:.6f}`. Доступен на закрытии 1m свечи (`timestamp + 60_000 ms`).",
        f"- **Поле `signal_barrier`:** обнаружено в исходнике (`{stats['signal_barrier_present']}`, непустых значений: {stats['signal_barrier_non_null']}). Поле **жёстко исключено** на уровне загрузчика (`src/data/loader.py`) и не используется в разметке, признаках, весах и фильтрации строк.",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    raw_df = load_all_raw(keep_forbidden_for_audit=True)
    audit_stats = run_data_audit(raw_df)
    save_audit_markdown(audit_stats)
    print("Аудит завершён. Отчёт сохранён в reports/data-audit.md")
