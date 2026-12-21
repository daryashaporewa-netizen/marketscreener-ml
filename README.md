# MarketScreener ML

Учебный командный проект: классификация направления временного ряда и воспроизводимый сервис инференса.

**Статус:** часть 1 (direction-state 1m) собрана, обучена на реальных данных и проверена; финальная модель — **E9 (XGBoost, 33 признака, RD-noise 25%)**, macro F1 0.5078 на holdout (см. `reports/model-card.md`). **Сдача:** 20 декабря 2026, 23:59 МСК.

## Рабочая доска команды

[Открыть GitHub Project — MarketScreener Hackathon 2026](https://github.com/users/daryashaporewa-netizen/projects/1)

| Представление | Назначение |
|---|---|
| [Kanban](https://github.com/users/daryashaporewa-netizen/projects/1/views/1) | Статусы задач и ближайшие дедлайны |
| [By Role](https://github.com/users/daryashaporewa-netizen/projects/1/views/2) | Задачи по направлениям работы |
| [Roadmap](https://github.com/users/daryashaporewa-netizen/projects/1/views/3) | Календарный план |
| [My Tasks](https://github.com/users/daryashaporewa-netizen/projects/1/views/4) | Задачи, назначенные текущему участнику |

Доска приватная; для просмотра и редактирования необходим отдельный доступ к GitHub Project. Все карточки связаны с Issues репозитория. Актуальный статус работы ведём на доске.

## Начать здесь
1. Выберите [роль](docs/roles.md) и согласуйте её с тимлидом.
2. Откройте [By Role](https://github.com/users/daryashaporewa-netizen/projects/1/views/2) или [Issues](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues), найдите задачи своей роли.
3. Прочитайте [план](docs/project-plan.md), [правила работы](CONTRIBUTING.md) и [интерфейсы](docs/contracts.md).
4. Возьмите первую незаблокированную задачу, назначьте себя, создайте ветку и сдайте результат через PR.

## Документация
- [Критерии готовности](docs/requirements.md)
- [Kanban и статусы](docs/kanban.md)
- [Риски](docs/risk-register.md)
- [Открытые вопросы](docs/open-questions.md)
- [Технические решения](docs/technical-decisions.md)

## Структура
| Папка | Содержание |
|---|---|
| src/data, src/labels | загрузка, аудит, метки |
| src/features, src | признаки, split, обучение, оценка, inference |
| src/service | сервис и валидация |
| src/transport | передача результатов |
| configs, manifests | параметры и версии |
| notebooks, reports | исследования и разрешённые отчёты |
| tests, fixtures | тесты и синтетические примеры |
| deployment | запуск |
| data, artifacts | локальные файлы, исключены из Git |

Данные получаем через согласованный закрытый канал; размещаем локально в data/raw. Не публикуем исходные и производные данные, закрытые спецификации, доступы и артефакты без разрешения. Публичность репозитория не отменяет NDA/IP. Проверенная CPU-среда: Python 3.11.18 (macOS), зависимости зафиксированы в `requirements.lock.txt`.

## Запуск (CPU, без GPU)

Финальная модель **E9 (XGBoost, 33 признака, RD-noise 25%)**: артефакт `artifacts/model_E9.joblib`
(передаётся отдельным каналом, не в Git), манифест `manifests/model-manifest.json`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip check
python -m pytest tests/ -v
```

Подробная инструкция и результаты проверки: [CPU-воспроизводимость (INT-06)](deployment/cpu-verification.md).
Полный прогон обучения E9 не подтверждён: фактический скрипт `run_e9_e10.py` не входит в открытый репозиторий.

Экспорт модели (требуется XGBoost JSON + данные на Moscow):

```bash
python scripts/export_e9_joblib.py --model artifacts/model_E9_XGB_rdnoise.json \
    --output artifacts/model_E9.joblib --manifest manifests/model-manifest.json --verify
```

Смоук на синтетических fixtures (без данных заказчика, автосгенерация в conftest.py):

```bash
pytest tests/test_inference.py tests/test_features.py tests/test_split.py -v
```

Сервис (инференс по контракту [64][6], схема: `docs/contracts.md`).
Конфигурация — переменные окружения (полный список: `configs/service.env.example`),
без секретов в репозитории. Подробная инструкция запуска, обновления и отката:
[deployment/README.md](deployment/README.md).

`ALLOWED_SYMBOLS` обязателен: без определённого списка допустимых инструментов
сервис не стартует (`manifests/dataset-manifest.json` в Git — аудиторский,
полного allowlist из 243 инструментов не содержит).

```bash
PREDICTOR_MODE=real \
  ARTIFACT_DIR=artifacts \
  MODEL_MANIFEST=manifests/model-manifest.json \
  ALLOWED_SYMBOLS=<список инструментов> \
  python -m src.service.app
# GET /healthz, GET /readyz, GET /metadata, POST /infer/direction, POST /ds/infer
```

Артефакт `artifacts/model_E9.joblib` передаётся закрытым каналом (не в Git);
`MODEL_MANIFEST` указывает на влитый `manifests/model-manifest.json`.
`python -m src.service.app` читает `HOST`/`PORT` из окружения, поэтому порт
не задаётся отдельно в строке запуска.

Откат сервиса к предыдущей модели: вернуть `MODEL_MANIFEST` на предыдущий
манифест и перезапустить (`/readyz` → `200`, smoke на fixture-окне, parity).
Предыдущий артефакт не удалять — откат должен быть возможен всегда.
Это откат развёртывания, а не переобучение модели.

CI: `.github/workflows/ci.yml` (установка зависимостей + `python -m pytest tests/ -v`, Python 3.11).
Тесты с реальной E9 пропускаются при отсутствии закрытого артефакта.
Отчёты: `reports/` (data-audit, model-card, reference_window, e9_test_log, integration).

## Быстрые ссылки команды
- [Все 34 задачи по ролям и срокам](docs/task-index.md)
- [Как разместить данные локально](data/README.md)
- [Настройка GitHub Projects](docs/kanban.md)
