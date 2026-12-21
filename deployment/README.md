# Запуск сервиса инференса direction-state 1m

Сервис по контракту `[64][6]` (64 бара × 6 колонок). Схема входа/выхода:
`docs/contracts.md`. Модель: финальная E9 (XGBoost, 33 признака, RD-noise 25%),
`manifests/model-manifest.json` + артефакт `artifacts/model_E9.joblib`.

## Требования

- Python 3.11.x (целевая версия команды).
- CPU. GPU-зависимостей нет; артефакт загружается на CPU.
- Зависимости фиксируются `requirements.lock.txt`.

## Конфигурация

Сервис читает конфигурацию **только из переменных окружения**
(`os.getenv`), без файла `.env` и без python-dotenv. `configs/service.env.example` —
это образец списка переменных, а не автоматически подхватываемый файл:
скрипты запуска ниже загружают его явно.

Секретов в репозитории нет и быть не должно: доступ к данным Заказчика
передаётся отдельным закрытым каналом и в конфигурации сервиса не участвует.

| Переменная | Дефолт | Смысл |
|---|---|---|
| `PREDICTOR_MODE` | `real` | `real` — боевая модель, `stub` — тестовая заглушка |
| `HOST` | `127.0.0.1` | адрес интерфейса |
| `PORT` | `8080` | порт |
| `ARTIFACT_DIR` | `artifacts` | каталог артефактов модели |
| `MODEL_MANIFEST` | `manifests/model-manifest.json` | манифест активной модели |
| `SCHEMA_VERSION` | `internal-1m/1` | версия внутреннего контракта |
| `SYMBOLS_SOURCE` | `manifests/dataset-manifest.json` | файл со списком допустимых инструментов |
| `ALLOWED_SYMBOLS` | — | явный список инструментов (приоритет над `SYMBOLS_SOURCE`) |
| `MAX_WINDOW_AGE_MS` | `900000` | порог устаревания окна (15 мин) |
| `CLOCK_SKEW_MS` | `0` | допуск расхождения часов с источником |
| `RD_LAG_MS` | `0` | задержка готовности `rd_value` после закрытия минуты |
| `REQUIRE_CLOSED_CONFIRMATION` | `false` | требовать подтверждение закрытости последнего бара |
| `TRUST_SOURCE_READY` | `false` | доверять `state=READY` из внешнего контракта как подтверждению закрытости |
| `REQUIRE_EXPLICIT_TIMESTAMPS` | `false` | требовать явные времена всех 64 точек |
| `LATENCY_BUDGET_MS` | `250` | бюджет задержки (только предупреждение в логах) |
| `STATE_DIR` | `.state` | каталог локального состояния |
| `LOG_LEVEL` | `INFO` | уровень журнала |
| `LOG_FORMAT` | `json` | `json` — структурированный журнал |

Полный список с комментариями: `configs/service.env.example`.

## Запуск

Из корня репозитория:

```bash
bash deployment/run.sh              # Linux/macOS
powershell -ExecutionPolicy Bypass -File deployment/run.ps1   # Windows PowerShell 5.1
```

Скрипт запуска написан для Windows PowerShell 5.1 (стандартная поставка Windows)
и сохраняет кодировку UTF-8 **с BOM**: без BOM парсер 5.1 читает файл как ANSI и
ломается на кириллических строках. `pwsh` (PowerShell 7) не требуется и может быть
не установлен.

Оба скрипта создают venv, устанавливают `requirements.lock.txt`, загружают
`.env` (если задан) и запускают сервис.

Вручную, без скриптов:

```bash
python -m venv .venv
. .venv/bin/activate                     # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt
```

**Сервис не стартует без определённого списка допустимых инструментов.**
`manifests/dataset-manifest.json` в git — аудиторский (содержит числа и
подмножество имён, не полный allowlist из 243 инструментов), поэтому он не годится
как источник `allowed_symbols`. При запуске без `ALLOWED_SYMBOLS` `main()` падает
до подъёма порта с явной ошибкой:

```
RuntimeError: сервис не запускается: не определён список допустимых инструментов —
… Задайте ALLOWED_SYMBOLS в окружении явным списком.
```

Это контролируемый отказ при старте (а не `503` на каждый запрос). `ALLOWED_SYMBOLS`
обязателен для любого режима, `stub` и `real`.

**В чистом клоне артефакта модели нет** (`artifacts/model_E9.joblib` передаётся
закрытым каналом, `*.joblib` в `.gitignore`), поэтому `real`-режим дополнительно
даст `/readyz` → `503 MODEL_MISSING` после старта.

Заглушка с явным списком (голый клон, `/readyz` → `200`):

```bash
PREDICTOR_MODE=stub \
  ALLOWED_SYMBOLS=SYNTH-A,SYNTH-B,SYNTH-C,SYNTH-D,SYNTH-E \
  python -m src.service.app
```

Боевой режим — после получения артефакта из закрытого канала (см. «Обновление
модели»):

```bash
PREDICTOR_MODE=real ARTIFACT_DIR=artifacts \
  MODEL_MANIFEST=manifests/model-manifest.json \
  ALLOWED_SYMBOLS=<список инструментов> \
  python -m src.service.app
```

`python -m src.service.app` читает `HOST`/`PORT` из окружения, поэтому порт
в строке запуска не задаётся.

## Контейнер

```bash
docker build -f deployment/Dockerfile -t msc-direction-api .
docker run --rm -p 8080:8080 \
  -e PREDICTOR_MODE=real \
  -e ALLOWED_SYMBOLS=SYNTH-A,SYNTH-B,SYNTH-C,SYNTH-D,SYNTH-E \
  -v "$PWD/artifacts:/work/project/artifacts:ro" \
  -v "$PWD/manifests:/work/project/manifests:ro" \
  msc-direction-api
```

`ALLOWED_SYMBOLS` обязателен и в контейнере (иначе образ упадёт при старте с той же
ошибкой). Боевой список инструментов передаётся из закрытого канала и в публичном
README не приводится; здесь — синтетические `SYNTH-*`.

Артефакт модели **не копируется в образ** (NDA, закрытый канал) — он монтируется
в `artifacts/` только для чтения. Сборка образа локально не проверялась
(см. «Ограничения»).

## Эндпоинты

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/healthz` | процесс жив (200 всегда, независимо от готовности модели) |
| `GET` | `/readyz` | готовность модели: `200` когда загружена, `503` с `reason`/`details` иначе |
| `GET` | `/metadata` | активные версии: `model_version`, `feature_schema_version`, `schema_version`, `mode`, `ready`, `is_placeholder_builder` |
| `POST` | `/infer/direction` | внутренний контракт (`WindowEnvelope`) |
| `POST` | `/ds/infer` | внешний контракт Заказчика `model-window-64x6-v1` (`ExternalEnvelope` + адаптер) |

Примеры (health/readiness работают в любом режиме):

```bash
curl -s localhost:8080/readyz
curl -s localhost:8080/metadata
```

Окна для `POST` — синтетические, генерируются (в git их нет, `.gitignore`):

```bash
python -m fixtures.generate          # 27 окон + fixtures/manifest.json
```

Готовые окна имеют фиксированную метку времени (ноябрь 2025, под тестовое
`NOW_MS` из `tests/api/conftest.py`). Против живого сервера они вернут `STALE`,
потому что реальное время старше порога `MAX_WINDOW_AGE_MS`. Чтобы получить
`READY`, сдвиньте окно на текущее время одной командой
(из корня репозитория, при запущенном сервисе):

```bash
python -c "import json,time,urllib.request; e=json.load(open('fixtures/ready_up_a.json')); now=int(time.time()*1000); it=e['items'][0]; d=(now-61000)-it['windowEndTimestamp']; it['windowStartTimestamp']+=d; it['windowEndTimestamp']+=d; it['timestamps']=[t+d for t in it.get('timestamps',[])]; e['generatedAt']=now; r=json.load(urllib.request.urlopen(urllib.request.Request('http://localhost:8080/infer/direction', data=json.dumps(e).encode(), headers={'content-type':'application/json'})))['results'][0]; print(r['status'], r['reason'], r['state'], r['model_version'])"
```

Вывод на реальной модели: `READY MODEL_PREDICTION 1 1.2.0-E9`
(проверено 21.12.2026). Окно сдвигается так, чтобы последнее закрытие
пришлось на `now - 1000` мс, поэтому бар закрыт и окно свежо.

## Обновление и откат модели

- [`update-model.md`](update-model.md) — процедура обновления;
- [`rollback-model.md`](rollback-model.md) — процедура отката.

Ключевое правило: предыдущий артефакт **не удаляется**, откат обязан быть возможен
всегда. Переключение выполняется через `MODEL_MANIFEST`, а не заменой файла на месте.

## Режим dry-run / shadow

Сервис **не публикует** результаты в production, **не отправляет** биржевые ордера
и **не меняет** состояние торговли. Он только отвечает на запросы инференса.
Включение источника сигналов и любой вывод в контур торговли — ответственность
команды проекта после приёмки (требование брифа).

Результаты direction-части **не являются trading-сигналом**: это классификация
состояния направления по окну из 64 минутных баров.

## Диагностика

| Симптом | Причина | Проверка |
|---|---|---|
| `/readyz` → `503`, `MODEL_MISSING` | артефакта нет в `ARTIFACT_DIR` | `ls artifacts/`; имя файла = `artifact_file` в манифесте |
| `/readyz` → `503`, `MODEL_CHECKSUM_MISMATCH` | файл не совпал с `sha256` в манифесте | `sha256sum artifacts/<file>` против манифеста |
| `/readyz` → `503`, `MODEL_SCHEMA_INCOMPATIBLE` | версии схемы/таймфрейма/порядка признаков не совпали | `/metadata`; `feature_order` в манифесте |
| `/readyz` → `503`, `MODEL_FORMAT_UNSUPPORTED` | у модели нет `predict_proba` или неизвестный `format` | `format` в манифесте (`joblib`/`npz_linear`/`sklearn_pickle`) |
| `is_placeholder_builder: true` в `/metadata` | общий билдер роли ML не найден | наличие `src/features/builder.py` |
| все ответы `INCOMPLETE` | `REQUIRE_CLOSED_CONFIRMATION=true` без метаданных | дефолт `false`; проверить env |
| ответы `STALE` на свежих данных | `MAX_WINDOW_AGE_MS` слишком мал или часы расходятся | `CLOCK_SKEW_MS`, `RD_LAG_MS` |

Журнал структурированный (`LOG_FORMAT=json`), содержит `processing_id`, символ,
статус и причину отказа. `features` и секреты в журнал не пишутся.

## Ограничения и объём проверки

- **`run.ps1` проверен полным прогоном** (21.12, Windows PowerShell 5.1):
  venv создан, `requirements.lock.txt` установлен (32 пакета), `pip check` →
  «No broken requirements found», сервис запущен, `healthz` 200,
  `readyz` 200 `{"ready": true, "mode": "real"}`,
  `metadata` → `model_version=1.2.0-E9`, `feature_schema_version=1.0.1`,
  `is_placeholder_builder=false`.
- **`deployment/run.sh` не исполнялся**: в среде разработки нет POSIX-bash
  (WSL не настроен). Содержит эквивалентные шаги; проверка — на Linux-среде.
- **Сборка Docker-образа не проверялась**: демон Docker недоступен.
  `deployment/Dockerfile` повторяет структуру проверенной сборки роли QA
  (`reports/evidence/doc-02-20261217/docker-build-context/Dockerfile`:
  закрепление базового образа по digest, установка из lock, `pip check`,
  non-root) и добавляет сервисный слой (`COPY src`, `EXPOSE`, `HEALTHCHECK`,
  `CMD`). Отличие, требующее проверки при первой сборке: образ задаёт
  `HOST=0.0.0.0`, потому что дефолт `127.0.0.1` делает сервер недоступным
  извне контейнера.
- **`requirements.lock.txt` неполный**: 30 закреплённых версий, но нет
  транзитивных `six` (нужен `python-dateutil`) и `threadpoolctl` (нужен
  `scikit-learn`). Подтверждено прогоном: pip подтянул обе при установке,
  `pip check` чист, то есть **запуск работает**, но эти две версии не закреплены —
  полная воспроизводимость не гарантирована. Дефект зафиксирован независимо
  (issue #22, комментарий engineerMLOps от 20.12); дополнение лока — вне роли API.
- **Целевая версия Python 3.11, локальный прогон — 3.13.** Независимые прогоны
  на 3.11.14 выполнены ролью QA (issue #21 на commit `c1ad7ca`, PR #62).
- **Внутренний контракт ≠ внешний.** `/ds/infer` принимает
  `model-window-64x6-v1`; поле `generatedAt` Заказчик присылает ISO-8601 строкой,
  `ExternalEnvelope` ожидает Unix мс. Расхождение зафиксировано (issue #21, PR #48),
  правка требует согласования формата — отдельный PR.
- **Сервис не читает `.env` автоматически** (нет python-dotenv). Скрипты загрузки
  делают это явно; `configs/service.env.example` — образец списка переменных.
