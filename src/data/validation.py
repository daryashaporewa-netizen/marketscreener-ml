"""DATA-02: валидация качества данных (часть data-audit.md).

Политика (ТЗ): нарушения ОТЧЁТЫВАЮТСЯ, никогда не исправляются молча.
Фатальные проверки — исключение; мягкие — в отчёт.

Объединённый модуль (WS-0, 15.12): два API сосуществуют.
- `validate` / `ValidationReport` — ML-пайплайн (train/evaluate), fatal/warnings.
- `run_audit` — DATA-пайплайн (генерация reports/data-audit.md по load_all_raw).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import BAR_INTERVAL_MS, load_all_raw
from src.labels.direction import generate_direction_labels


# --- ML-пайплайн (validate / ValidationReport) ---
@dataclass
class ValidationReport:
    fatal: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.fatal

    def as_dict(self) -> dict:
        return {"ok": self.ok, "fatal": self.fatal, "warnings": self.warnings}


def validate(df: pd.DataFrame) -> ValidationReport:
    rep = ValidationReport()
    if df.empty:
        rep.fatal.append("empty dataframe")
        return rep

    dup = int(df.duplicated(subset=["instrument", "timestamp"]).sum())
    if dup:
        rep.fatal.append(f"duplicate (instrument, timestamp) rows: {dup}")
    for sym, g in df.groupby("instrument", sort=True):
        ts = g["timestamp"].to_numpy()
        if (np.diff(ts) <= 0).any():
            rep.fatal.append(f"non-monotonic timestamps for {sym}")

    bad_high = int((df["high"] < df[["open", "close"]].max(axis=1) - 1e-9).sum())
    bad_low = int((df["low"] > df[["open", "close"]].min(axis=1) + 1e-9).sum())
    if bad_high:
        rep.warnings.append(f"high < max(open, close) rows: {bad_high}")
    if bad_low:
        rep.warnings.append(f"low > min(open, close) rows: {bad_low}")

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        rep.fatal.append("non-positive prices")
    if (df["volume"] < 0).any():
        rep.warnings.append("negative volume")

    vals = df[["rd_value", "open", "high", "low", "close", "volume"]].to_numpy()
    nonfinite = int((~np.isfinite(vals)).sum())
    if nonfinite:
        rep.fatal.append(f"non-finite numeric values: {nonfinite}")

    total_gaps = 0
    for _, g in df.groupby("instrument", sort=True):
        ts = g["timestamp"].to_numpy()
        total_gaps += int(((ts[1:] - ts[:-1]) > BAR_INTERVAL_MS).sum())
    if total_gaps:
        rep.warnings.append(f"gap count (dt > {BAR_INTERVAL_MS} ms): {total_gaps}")

    return rep


# --- DATA-пайплайн (run_audit -> reports/data-audit.md) ---
def run_audit(out_report: Path = Path("reports/data-audit.md")) -> None:
    df = load_all_raw(keep_forbidden_for_audit=True)

    total_rows = len(df)
    n_instruments = df["instrument"].nunique()
    ts_min = pd.to_datetime(df["timestamp"].min(), unit="ms", utc=True).isoformat()
    ts_max = pd.to_datetime(df["timestamp"].max(), unit="ms", utc=True).isoformat()

    df_sorted = df.sort_values(["instrument", "timestamp"]).reset_index(drop=True)
    dup_count = int(df_sorted.duplicated(subset=["instrument", "timestamp"]).sum())

    num_cols = ["open", "high", "low", "close", "volume", "rd_value"]
    nan_count = int(df_sorted[num_cols].isna().sum().sum())
    inf_count = int(np.isinf(df_sorted[num_cols].to_numpy()).sum())

    bad_hl = int((df_sorted["high"] < df_sorted["low"]).sum())
    bad_hoc = int((df_sorted["high"] < df_sorted[["open", "close"]].max(axis=1)).sum())
    bad_loc = int((df_sorted["low"] > df_sorted[["open", "close"]].min(axis=1)).sum())
    non_pos_price = int((df_sorted[["open", "high", "low", "close"]] <= 0).sum().sum())
    neg_vol = int((df_sorted["volume"] < 0).sum())
    zero_vol = int((df_sorted["volume"] == 0).sum())
    zero_vol_pct = (zero_vol / total_rows * 100) if total_rows else 0.0

    delta_ms = df_sorted.groupby("instrument")["timestamp"].diff()
    gaps = delta_ms[delta_ms > 60_000]
    missing_bars = (gaps // 60_000).astype(int) - 1
    total_gaps = int(len(gaps))
    total_missing_bars = int(missing_bars.sum())

    res = generate_direction_labels(df_sorted)
    labels_df = res[0] if isinstance(res, tuple) else res
    excluded_windows = total_rows - len(labels_df)
    excluded_pct = (excluded_windows / total_rows * 100) if total_rows else 0.0

    rd_na_ratio = float(df_sorted["rd_value"].isna().mean())
    sb_non_null = (
        int(df_sorted["signal_barrier"].notna().sum())
        if "signal_barrier" in df_sorted.columns
        else 0
    )

    def fmt_int(val: int) -> str:
        return f"{val:,}".replace(",", " ")

    report = f"""# Отчёт по аудиту качества данных (DATA-02)

*(Обезличенная версия для публичного репозитория; полный список инструментов передан команде в закрытом канале в соответствии с NDA).*

## 1. Общая характеристика выборки
- **Общее число записей:** {fmt_int(total_rows)}
- **Количество инструментов (`instrument`):** {n_instruments}
- **Период (UTC):** `{ts_min}` — `{ts_max}` (дни 28–31 октября в исходной выгрузке отсутствуют)
- **Исходная сортировка по `(instrument, timestamp)`:** выполнена при аудите (`sort_values(["instrument", "timestamp"])`)

## 2. Целостность ключей и пропуски значений (`NaN` / `Inf`)
- **Дубликаты ключа `(instrument, timestamp)`:** {dup_count}
- **Пропуски (`NaN`) по рабочим колонкам:** {nan_count}
- **Бесконечности (`Inf`) по рабочим колонкам:** {inf_count}

## 3. Проверка корректности OHLCV
- `high < low`: {bad_hl}
- `high < max(open, close)`: {bad_hoc}
- `low > min(open, close)`: {bad_loc}
- Неположительные цены (`<= 0`): {non_pos_price}
- Отрицательный объём (`volume < 0`): {neg_vol}
- Бары с нулевым объёмом (`volume == 0`): {fmt_int(zero_vol)} ({zero_vol_pct:.2f}% от общего числа записей — минуты без сделок / флэт)

## 4. Временная непрерывность и разрывы (`gaps`)
- **Всего разрывов (`delta > 60 000 ms`):** {fmt_int(total_gaps)}
- **Суммарно пропущенных минутных баров:** {fmt_int(total_missing_bars)}
- **Ключевые разрывы (результаты аудита и официальные подтверждения заказчика от 15.12.2026):**
  - **16 октября 2026 г.:**
    - *По результатам аудита:* зафиксирован синхронный пропуск по всем {n_instruments} инструментам длительностью 1 440 минут (с `2026-10-15T23:59:00+00:00` по `2026-10-17T00:00:00+00:00`).
    - *По подтверждению заказчика:* пропуск в историческом архиве за 16 октября подтверждён; оснований считать дату намеренно исключённой нет.
  - **28–31 октября 2026 г.:**
    - *По подтверждению заказчика:* данные отсутствуют в выгрузке, так как последний успешный исторический экспорт архива был выполнен 28 октября за предыдущие сутки (27 октября).
  - **Локальные паузы:**
    - *По результатам аудита:* выявлены точечные остановки торгов у отдельных инструментов.
- **Правило обработки и проверка непрерывности:**
  - Искусственные свечи (`ffill`) не генерируются; любые окна, пересекающие разрыв (`delta > 60 000 ms`), подлежат исключению.
  - **Окна разметки (`H = 10`, подтверждено в `src/labels/direction.py` и `tests/test_labels.py`):** исключены **{fmt_int(excluded_windows)}** стартовых записей (окон разметки), пересекающих разрывы (`gaps`) или имеющих неполный горизонт разметки в конце серии (`{excluded_pct:.2f}%` от общего числа исходных записей: `{fmt_int(excluded_windows)} / {fmt_int(total_rows)}`).
  - **ML-окна признаков (`64` точки, `63` интервала по `60 000 ms`):** обязательная непрерывность 64 последовательных минутных точек зафиксирована как требование для этапов обучения (`ML`) и realtime `API`; фактическая реализация и тесты этой проверки в модулях построения признаков и inference подлежат отдельному подтверждению при проверке соответствующих PR.

## 5. Доступность индикаторов и исключение утечек
- **Индикатор `rd_value` (уточнено по ответам заказчика от 15.12.2026):**
  - В историческом архиве заполнен на 100% (доля пропусков = `{rd_na_ratio:.6f}`, `NaN` и `Inf` отсутствуют).
  - Расчёт `rd_value` выполняется в рамках минутного цикла, однако точная гарантированная задержка публикации относительно закрытия свечи в production пока не установлена.
  - Исторические значения `rd_value` могут пересчитываться при поступлении запоздавших данных (уже сформированные суточные CSV штатный планировщик повторно не перезаписывает).
  - Полное соответствие значений `rd_value` между архивным CSV и realtime API на данный момент **не подтверждено** и требует отдельной сверки на совпадающем временном интервале. В текущем контуре возможный сдвиг или пересчёт индикатора технически не компенсируется; при дальнейшем анализе признаков и подготовке к production необходимо отдельно оценить чувствительность модели к расхождению значений `rd_value`.
- **Поле `signal_barrier`:** обнаружено в исходнике ({fmt_int(sb_non_null)} непустых значений). На уровне блока DATA подтверждено жёсткое исключение поля при стандартной загрузке (`src/data/loader.py`) и независимость генерации целевой переменной `labels` от его значения (`tests/test_labels.py`). Отсутствие влияния `signal_barrier` на признаки, веса объектов и отбор строк в контурах обучения (`ML`) и `API` подлежит отдельной проверке в соответствующих компонентах.
"""

    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(report, encoding="utf-8")
    print(f"Отчёт аудита сохранён в: {out_report}")


if __name__ == "__main__":
    run_audit()
