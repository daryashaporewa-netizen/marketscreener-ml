# Доказательства проверки внешнего API заказчика

Каталог содержит синтетические кейсы для воспроизводимой проверки
`scripts/check_ds_source.py`. Нужны для независимого подтверждения выводов PR:
прогон возможен без доступа к API заказчика и без закрытых данных.

Синтетика использует фейковые символы `SYNTH-A`/`SYNTH-B`. Реальные имена
инструментов в каталоге отсутствуют (NDA).

## Воспроизведение

```bash
python fixtures/ds_check/generate_cases.py          # перегенерировать кейсы
python scripts/check_ds_source.py \
    fixtures/ds_check/valid_int_generated_at.json \
    --allow-any-symbol --now-ms 1797620374643
```

Кейсы с `int generatedAt` прогонять **без** `--force-generated-at` — подмена
исказила бы проверку возраста. Флаг нужен только для `iso_generated_at.json`.

`cases-manifest.json` — SHA-256 каждого кейса; перегенерация обязана дать те же
хеши (генератор детерминирован).

## Ожидаемые исходы

| Кейс | Ожидание | Что проверяет |
|---|---|---|
| `valid_int_generated_at.json` | `BLOCKER=0`, exit 0 | эталон: `int generatedAt`, `state=READY`, 64×6 проходит весь контракт |
| `iso_generated_at.json` | `BLOCKER=1`, exit 1 | воспроизводит блокер реального API: `generatedAt` ISO-8601 строкой |
| `rd_provenance_lag.json` | `BLOCKER=0`, exit 0 | расчёт лага RD: `SYNTH-A` 19.8 с, `SYNTH-B` 42.1 с — разные, чтобы показать реальный подсчёт, а не константу |
| `missing_state.json` | `BLOCKER=0`, exit 0 | отсутствующий `state`: диагностика обязана показать, что адаптер выставит `lastBarClosed=True` независимо от `trust_source_ready` |
| `unknown_state.json` | `BLOCKER=1`, exit 1 | неизвестное `state` (`OK`) → `SCHEMA_ERROR/SCHEMA_BAD_DTYPE` |
| `missing_points.json` | `BLOCKER=1`, exit 1 | `READY` без `pointsCollected`/`expectedPoints` → `SCHEMA_POINT_COUNT_MISMATCH` |
| `stale_envelope.json` | `BLOCKER=1`, exit 1 | `generatedAt` старше 900 000 мс → `STALE/STALE_ENVELOPE_GENERATED_AT` |

## Режим валидации

Скрипт проверяет в **reference/default mode**, а не в настройках работающего
сервиса. Значения печатаются в шапке вывода:

```
max_window_age_ms=900000   clock_skew_ms=0   rd_lag_ms=0
require_closed_confirmation=False
require_explicit_timestamps=False
trust_source_ready=False
```

Совпадают с дефолтами `src/service/config.py` на момент правки. Расхождение с
прод-конфигом — известное ограничение, а не скрытое допущение.

## Транскрипт (эталонный кейс)

```
==============================================================================
ПРОВЕРКА СООТВЕТСТВИЯ РЕАЛЬНЫХ ДАННЫХ ЗАКАЗЧИКА КОНТРАКТУ API
файл: fixtures/ds_check/valid_int_generated_at.json
now_ms = 1797620374643 (задан явно)
режим: только чтение, схема и валидатор не изменяются
режим валидации: REFERENCE/DEFAULT (не настройки работающего сервиса):
    max_window_age_ms=900000
    clock_skew_ms=0
    rd_lag_ms=0
    require_closed_confirmation=False
    require_explicit_timestamps=False
    trust_source_ready=False
==============================================================================

--- translate(trust_source_ready=False) [прод-дефолт] ---
--- translate(trust_source_ready=True) [старое поведение] ---

==============================================================================
НАХОДКИ
==============================================================================
[NOTE    ] generatedAt: присутствует: 1797620341000
[NOTE    ] rdProvenance: нет записей происхождения RD — лаг не измеряется
[NOTE    ] translate item#0 (SYNTH-A): переведён во внутреннее окно; source_state='READY'
[NOTE    ] translate item#0 (SYNTH-A): переведён во внутреннее окно; source_state='READY'
[NOTE    ] валидатор item#0: принято (READY): symbol='SYNTH-A', array=(64, 6), num_points=64, окно [1797616500000..1797620280000]
[NOTE    ] непрерывность баров: СВЕРКА ДЕКЛАРАТИВНА. Адаптер выводит timestamps арифметически из windowStart (contract_ds._derive_timestamps), поэтому проверка шага в валидаторе всегда видит ровно 60000 мс. Реальная непрерывность баров источника через /ds/infer не проверяется
[NOTE    ] поля items[]: обнаруженные ключи: ['expectedPoints', 'features', 'pointsCollected', 'reason', 'state', 'symbol', 'windowEndTimestamp', 'windowStartTimestamp']
[NOTE    ] проверка инструмента: ПРОПУЩЕНА намеренно (--allow-any-symbol). Список допустимых инструментов в main отсутствует: manifests/dataset-manifest.json не опубликован ролью DATA, поэтому сверку symbol нельзя выполнить

------------------------------------------------------------------------------
ИТОГО: BLOCKER=0  MISMATCH=0  NOTE=8
------------------------------------------------------------------------------
ВЫВОД: расхождений не обнаружено.
```

## Следы реальных снимков

Проверка выполнялась на двух живых ответах
`GET /api/ml/ds/feature-windows?...&readyOnly=true`. Тела снимков в репозиторий
не попадают (закрытые имена инструментов, NDA) — фиксируются только контрольные
суммы и метаданные, которые содержимого не раскрывают.

| Снимок | `generatedAt` | Окна | SHA-256 файла |
|---|---|---|---|
| 1 | 2026-12-18T18:59:34.643Z | 8 | **не сохранён** — файл перемещён вне рабочей папки до фиксации хеша |
| 2 | 2026-12-18T19:23:58.942Z | 4 | `7b4dc59865a237501ee0cb42dca621c73372f32e9c2126195d69492b88e61e1a` (42758 байт) |

Вывод по обоим снимкам: `BLOCKER=1 MISMATCH=0`, единственный блокер — тип
`generatedAt`. Числовые итоги воспроизводятся кейсом `iso_generated_at.json`.

Отсутствие хеша снимка 1 — пробел в доказательствах, а не мелочь: независимый
проверющий может подтвердить только снимок 2. Утверждение «2 снимка, 12 окон»
опирается на лог прогона, не на сохраняемый артефакт.

## Что остаётся непроверенным

- **Непрерывность баров.** Адаптер выводит timestamps арифметически из
  `windowStart`, поэтому проверка шага всегда видит ровно 60 000 мс.
- **Сверка `symbol`.** `manifests/dataset-manifest.json` не опубликован.
- **Не-READY состояния источника.** `readyOnly=true` — реальных `WARMUP`/`GAP`/
  `STALE`/`INCOMPLETE` из API не наблюдались; кейсы `unknown_state`/
  `missing_points` моделируют их синтетикой.
- **Границы интервалов RD** (00:00/04:00/08:00 UTC) не покрыты ни одним снимком.
