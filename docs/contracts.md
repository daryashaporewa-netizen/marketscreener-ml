# Предварительные внутренние интерфейсы
Согласовать до реализации. Не официальный внешний контракт.

- DATA → ML: ключ instrument + timestamp UTC, наблюдения; отдельная таблица меток по ключу с моментом доступности. Разрывы отмечаем; не выдумываем наблюдения.
- ML → API: единый feature builder, схема и порядок полей, длина окна, классы, версии и артефакт. Заглушка того же интерфейса только для тестов.
- API → INT: внутренний versioned payload с инструментом, TF, концом окна, временем результата, классом, confidence, версиями, статусом и ID обработки. Ошибка — диагностический статус без прогноза.
- INT: ключ идемпотентности instrument + TF + window_end + model_version; повтор не создаёт новый результат.
- Точная семантика timestamp, свежесть, состояния и внешний формат уточняются в закрытом канале.

## Конкретизация внутреннего формата (API-01, schema_version 1.0.0)

Реализовано в `src/service/schemas.py`; источник истины — этот раздел.

### Вход (RequestEnvelope / RequestItem)

- `timeframe` = `"1m"`, `lookback_steps` = 64, `feature_columns` =
  `["rd_value", "open", "high", "low", "close", "volume"]` (фиксированный порядок).
- `features`: массив `64 x 6`, строки от старых баров к новым, последняя строка = бар t.
- `window_start_timestamp` / `window_end_timestamp`: Unix ms UTC;
  `window_start = window_end - 63 * 60000`. Сетка баров подразумевается закрытой.
- `instrument`: внутренний ключ (в CSV организатора колонка называется `symbol`;
  loader переименовывает при загрузке).

### Выход (ResponseEnvelope / ResponseItem)

- `state` (внутренний): `READY` | `WARMUP` | `STALE` | `INVALID`;
  **внешний** (ТЗ, ответ 15.12): `READY` | `WARMUP` (STALE/INVALID маппятся на WARMUP).
- `reason` (внутренний): `OK` | `NO_SIGNAL_WARMUP` | `NO_SIGNAL_STALE` |
  `NO_SIGNAL_INVALID_SHAPE` | `NO_SIGNAL_INVALID_VALUES` | `NO_SIGNAL_GAP` |
  `NO_SIGNAL_UNCLOSED` | `NO_SIGNAL_VERSION_MISMATCH`;
  **внешний** (ТЗ): `null` при READY, иначе `not_enough_points` | `gap_detected` |
  `stale_data` | `missing_joined_rows`.
- `class_name`: `SELL_HOLD` | `NEUTRAL` | `BUY_HOLD` — заполняется ТОЛЬКО при `state=READY`;
  иначе `null` (диагностический статус без прогноза, критерий 1 ТЗ).
- `confidence`: вероятность класса (только READY).
- `points_collected` / `expected_points`: число полученных баров / ожидаемых (64).
- `result_timestamp`: Unix ms UTC момента обработки.
- `schema_version` / `contract_version` / `model_version` / `feature_version` /
  `label_version`: версии артефактов (`contract_version` = `model-window-64x6-v1`).
- `processing_id`: UUID обработки (для логов и трассировки).

### Политика состояний

| Случай | state (внутр.) | reason (внутр.) | Внешний state | Внешний reason | Сигнал |
|---|---|---|---|---|---|
| валидное окно 64x6 | READY | OK | READY | `null` | есть |
| окно < 64 баров | WARMUP | NO_SIGNAL_WARMUP | WARMUP | not_enough_points | нет |
| `now - window_end > 900000 мс` (MSC_MAX_STALENESS_MS, 15 мин) | STALE | NO_SIGNAL_STALE | WARMUP | stale_data | нет |
| `now - window_end < 60000 мс` (бар ещё не закрыт) | INVALID | NO_SIGNAL_UNCLOSED | WARMUP | gap_detected | нет |
| неверная форма (не 64x6, несовпадение start/end) | INVALID | NO_SIGNAL_INVALID_SHAPE | WARMUP | gap_detected | нет |
| NaN/Inf в окне | INVALID | NO_SIGNAL_INVALID_VALUES | WARMUP | missing_joined_rows | нет |
| разрывы сетки (явные timestamp'ы) | INVALID | NO_SIGNAL_GAP | WARMUP | gap_detected | нет |
| версия модели не совпадает с ожидаемой | INVALID | NO_SIGNAL_VERSION_MISMATCH | WARMUP | missing_joined_rows | нет |

Разрывы — только диагностический статус, арифметического заполнения нет (ТЗ).
Незакрытый бар никогда не считается закрытым (ТЗ).
Внешний формат (ТЗ, ответ 15.12): состояния только `READY`/`WARMUP`, `reason=null`
при READY; внутренний state/reason сохраняется в структурированных логах.

### Внешний контракт (harness организатора)

По разделу ТЗ «Контракт интеграции и online-ready-поведения»: основной действующий
1m DS-контракт — `lookbackSteps=64`, шесть колонок в порядке
`rd_value, open, high, low, close, volume`, строки от старых к новым.
Внешний формат — **camelCase + `symbol`**; реализован в `src/service/schemas.py`
через Pydantic-алиасы (13.12):

- **Вход `/predict` принимает оба формата** — внешний (camelCase/symbol) и
  внутренний (snake_case/instrument); оба валидны.
- **Выход всегда внешний** (camelCase/symbol): FastAPI сериализует ответ по алиасам.

| Внешнее (ТЗ) | Внутреннее (наш код) |
|---|---|
| `contractVersion` | `contract_version` (`model-window-64x6-v1`) |
| `symbol` | `instrument` |
| `lookbackSteps` | `lookback_steps` |
| `featureColumns` | `feature_columns` |
| `generatedAt` | `generated_at` |
| `windowStartTimestamp` | `window_start_timestamp` |
| `windowEndTimestamp` | `window_end_timestamp` |
| `pointsCollected` / `expectedPoints` | `points_collected` / `expected_points` |
| `resultTimestamp` | `result_timestamp` |
| `className` | `class_name` |
| `reason` (`null` при READY) | `reason` (внутр. `OK`/`NO_SIGNAL_*`) |
| `schemaVersion` / `modelVersion` / `featureVersion` / `labelVersion` | `schema_version` / `model_version` / `feature_version` / `label_version` |
| `processingId` | `processing_id` |
| `features` (в элементе) | `features` (вход; в ответе — эхо входного окна) |

Envelope: `contractVersion, timeframe, lookbackSteps, featureColumns, generatedAt, items` —
в ответе `lookbackSteps`/`featureColumns` эхо-возвращаются из запроса.
Элемент ответа содержит `symbol, state, reason, pointsCollected, expectedPoints,
границы окна, features` (по ТЗ, ответ 15.12: элемент содержит symbol, state, reason,
количество точек, границы окна и features).

Поведение (совпадает с политикой состояний выше): только валидное READY-окно
допускается к inference; WARMUP/STALE/INVALID — диагностический статус без
сигнала; дубликат `symbol + timeframe + windowEndTimestamp + model_version`
обрабатывается идемпотентно (publisher); gaps — без арифметического
восстановления timestamps; retry только transient-ошибок, 4xx не повторяется.
