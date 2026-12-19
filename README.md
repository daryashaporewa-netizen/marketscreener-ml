# MarketScreener ML

Учебный командный проект: классификация направления временного ряда и воспроизводимый сервис инференса.

**Статус:** часть 1 (direction-state 1m) собрана, обучена на реальных данных и проверена; выбранная модель — **Б (full, 33 признака)**, macro F1 0.5033 на holdout (см. `reports/model-card.md`). **Сдача:** 20 декабря 2026, 23:59 МСК.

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

Данные получаем через согласованный закрытый канал; размещаем локально в data/raw. Не публикуем исходные и производные данные, закрытые спецификации, доступы и артефакты без разрешения. Публичность репозитория не отменяет NDA/IP. Python 3.11 — предварительный выбор.

## Запуск (CPU, без GPU)

Выбранная модель **Б (full, 33 признака)**: артефакт `artifacts/model_direction_B.txt`,
манифест `manifests/model-manifest-B.json`, дефолт конфига `features.extended: full`.
Повторить на данных (дерево `raw/marketscreener/<YYYY-MM-DD>/<SYMBOL>.csv`):

```bash
pip install -r requirements.txt
# разметка + обучение + оценка на holdout (один раз; выбор модели — только на val)
python -m src.train    --data <path-to-raw> --extended full \
        --model-out artifacts/model_direction_B.txt --manifest-out manifests/model-manifest-B.json
python -m src.evaluate --data <path-to-raw> --model artifacts/model_direction_B.txt \
        --out reports/evaluation_B.md
pytest                                        # тесты (вкл. интеграционный + parity)
```

Смоук на синтетических fixtures (без данных заказчика):

```bash
python fixtures/generate_fixtures.py          # синтетические данные + окна
python -m src.train    --data fixtures/data/synthetic_1m.csv
python -m src.evaluate --data fixtures/data/synthetic_1m.csv --model artifacts/model_direction.txt
```

Сервис (инференс по контракту [64][6], схема: `docs/contracts.md`):

```bash
MSC_MODEL_PATH=artifacts/model_direction_B.txt MSC_MODEL_VERSION=1.1.0-B \
  uvicorn src.service.app:app --port 8000
# GET /health, GET /readiness, POST /predict
```

Откат к базовой модели v1.1.0 (23 признака): `configs/training.yaml`
`features.extended: none` + `artifacts/model_direction_v110.txt`.

CI: `.github/workflows/ci.yml` (flake8 -> black -> pytest, Python 3.11).
Отчёты: `reports/` (data-audit, evaluation_{v110,A,B}, model-card, integration).

## Быстрые ссылки команды
- [Все 34 задачи по ролям и срокам](docs/task-index.md)
- [Как разместить данные локально](data/README.md)
- [Настройка GitHub Projects](docs/kanban.md)
