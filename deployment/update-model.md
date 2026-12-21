# Обновление модели

Переключение сервиса на новую версию модели. Сервис не переобучается: он
загружает готовый артефакт по манифесту. Механизм — указатель `MODEL_MANIFEST`,
а не замена файла на месте.

## Правила

- Имя артефакта включает версию и **неизменяемо** (`model_E9.joblib`,
  `model_E10.joblib`, …). Перезапись существующего артефакта запрещена.
- **Предыдущий артефакт никогда не удаляется** — он остаётся целью отката.
- Манифест новой версии кладётся рядом (`manifests/model-manifest-E10.json`),
  а не поверх активного. Активный — `manifests/model-manifest.json`.
- Секретов в манифесте нет; сам артефакт передаётся закрытым каналом и в Git
  не попадает (`artifacts/` в `.gitignore`, `*.joblib`).

## Процедура

### 1. Получить артефакт и манифест

Роль ML передаёт `model_<версия>.joblib` и манифест согласованным закрытым
каналом. Требование к содержимому манифеста:

| Ключ | Обязателен | Проверяет сервис |
|---|---|---|
| `model_version` | да | сверка с `MODEL_VERSION`, если задан |
| `artifact_file` | да | имя файла в `ARTIFACT_DIR` |
| `format` | да | `joblib` / `npz_linear` / `sklearn_pickle` |
| `feature_schema_version` | да | сверка с `SCHEMA_VERSION`-совместимостью |
| `sha256` | да | сверяется **до** десериализации |
| `timeframe`, `lookbackSteps`, `input_columns`, `classes`, `feature_order` | желательно | диагностика несоответствия |

### 2. Положить артефакт

```bash
cp <полученный>/model_E10.joblib artifacts/model_E10.joblib
cp <полученный>/model-manifest-E10.json manifests/model-manifest-E10.json
```

### 3. Проверить SHA-256 до переключения

```bash
sha256sum artifacts/model_E10.joblib
python -c "import json;print(json.load(open('manifests/model-manifest-E10.json'))['sha256'])"
```

Значения обязаны совпасть. Расхождение — не переключаться, вернуть ролью ML
пересобранный артефакт. Сервис при несовпадении откажет сам
(`MODEL_CHECKSUM_MISMATCH`), но проверять заранее дешевле, чем ловить 503.

### 4. Проверить совместимость до переключения

Минимум: `format` поддерживается, `classes` = `{SELL_HOLD:-1, NEUTRAL:0, BUY_HOLD:1}`,
`feature_order` совпадает с `feature_names` общего билдера
(`src/features/builder.py`). Сервис сверяет `builder.feature_names` с
`model.feature_names_in_` как **упорядоченные** списки (`app.py`), поэтому
порядок, а не только состав, должен совпадать.

### 5. Переключить указатель

```bash
cp manifests/model-manifest-E10.json manifests/model-manifest.json
```

Либо направить `MODEL_MANIFEST` на файл новой версии, не трогая активный:

```bash
MODEL_MANIFEST=manifests/model-manifest-E10.json \
  ALLOWED_SYMBOLS=<список инструментов> \
  python -m src.service.app
```

Второй вариант предпочтительнее для проверки: он не меняет состояние репозитория
и откатывается сменой одной переменной окружения.

`ALLOWED_SYMBOLS` обязателен в любом варианте запуска — без него сервис не стартует
(см. [README](README.md), раздел «Запуск»).

### 6. Перезапустить и проверить готовность

```bash
curl -s localhost:8080/readyz      # ожидаем {"ready": true, ...} , HTTP 200
curl -s localhost:8080/metadata    # model_version = новая версия
```

В `/metadata` смотреть четыре поля: `model_version`, `feature_schema_version`,
`mode` (`real`), `is_placeholder_builder` (`false`). Если
`is_placeholder_builder: true` — общий билдер роли ML не найден, сервис работает
на заглушке и признаётся непригодным к приёмке.

### 7. Smoke и parity

```bash
python -m pytest tests/api/test_parity.py -q
python -m pytest tests/api -q
```

`tests/api/test_parity.py` сверяет offline (роль ML, `src/infer.predict_window`)
и online (`POST /infer/direction`) на одном окне — это главный критерий API-05.
Без артефакта в `artifacts/` эти тесты пропускаются (`skip`), а не падают:
в CI артефакта нет по NDA.

### 8. Зафиксировать смену

- `model_version` в ответах и журнале сменился;
- запись в `docs/technical-decisions.md` (какая версия, почему, sha256);
- предыдущий артефакт и его манифест остались на месте.

## Отказ от переключения

Сервис при несоответствии **не откатывается молча** в заглушку: `/readyz` даёт
`503` с `reason` (`MODEL_MISSING`, `MODEL_CHECKSUM_MISMATCH`,
`MODEL_VERSION_MISMATCH`, `MODEL_SCHEMA_INCOMPATIBLE`,
`MODEL_FORMAT_UNSUPPORTED`, `MODEL_LOAD_FAILED`, `MODEL_PREDICT_FAILED`) и
`details`. Каждый запрос в этом состоянии — `MODEL_ERROR`, без прогноза.
Это намеренное поведение: ложный прогноз опаснее отказа.
