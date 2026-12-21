# INT-06 — воспроизводимость на CPU

Проверка 21.12.2026: macOS, CPU, Python 3.11.18. Исходный commit
`58c233c` (PR #59, включает INT-05). Подготовлена новая изолированная
среда из чистой копии отслеживаемых файлов. В lock-файл добавлены
транзитивные зависимости six и threadpoolctl, остальные версии сохранены.

## Окружение

Из корня свежего клона с Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip check
python -m pytest tests/ -q -rs
```

При проверке использован uv 0.11.7 с локальным кэшем пакетов
(`uv pip install --offline --python .venv/bin/python -r requirements.lock.txt`).
Установлены 32 пакета; `uv pip check` не выявил конфликтов.
Для LightGBM и XGBoost необходимо наличие системных библиотек,
требуемых их CPU-сборками. Проверена macOS, не все платформы.

## Публичный проверочный прогон (синтетика, LightGBM)

Тесты создают синтетические fixtures. После первого прогона:

```bash
mkdir -p artifacts/int06-smoke
python -m src.train --data fixtures/data/synthetic_1m.csv \
  --model-out artifacts/int06-smoke/model.txt \
  --manifest-out artifacts/int06-smoke/manifest.json
python -m src.evaluate --data fixtures/data/synthetic_1m.csv \
  --model artifacts/int06-smoke/model.txt \
  --out artifacts/int06-smoke/evaluation.md
python -m pytest tests/test_inference.py -q
```

Проверены внутренний генератор меток v1.1.0, построение признаков,
time split, обучение LightGBM, запись локального артефакта и отчёта
(52 тестовых примера), inference на синтетическом окне: READY, 10 тестов inference пройдены.
Результаты синтетического прогона не являются метриками финальной E9.

## Проверка готовой E9 (закрытые материалы)

Разместить разрешённый `model_E9.joblib` в `artifacts/`, исходные CSV
заказчика — в `data/raw/marketscreener-2026-10-v1/raw/`.
Файлы не коммитить. Манифест финальной модели остаётся неизменным.

```bash
python -m fixtures.integration.check_fixtures
python -m pytest tests/ -q -rs
python -m scripts.evaluate_e9 --data data/raw/marketscreener-2026-10-v1/raw
```

Оценка E9 загружает модель с проверкой SHA-256, заново рассчитывает
метки и 33 признака, выполняет хронологическое разбиение 60/20/20
с embargo=11 отдельно по инструментам. Скрипт выводит только агрегированные
метрики классификации, не сохраняет сырые данные и предсказания.

| Проверка | Результат |
|---|---|
| Полный набор тестов без E9 | 262 passed, 19 skipped |
| Полный набор тестов с E9 | 281 passed |
| Fixtures интеграции | Все проверки пройдены |
| SHA-256 E9 | Совпадает с манифестом |
| Train / validation / test | 4 819 848 / 1 604 849 / 1 607 655 |
| E9 Macro F1 / Accuracy | 0.507811 / 0.535619 |
| Confusion matrix E9 | Все 9 значений совпали с reports/evaluation.md |
| Offline/API parity и mock receiver | Подтверждены тестами INT-05 |

Пропуски без артефакта ожидаемы. Предупреждения AnyIO и формата
сериализации XGBoost зафиксированы в отчёте INT-05 и не приводят
к ошибкам. Запуск и rollback сервиса уточняются в API-06 (#22).

## Открытые условия приёмки

- Фактическое обучение финальной E9 выполнено закрытым
  `run_e9_e10.py`. Публичный `scripts/train_e9.py` — reference only,
  а `src.train` обучает LightGBM, не E9. Повторное обучение E9 не выполнено.
- Для полной CPU-воспроизводимости нужны разрешённый доступ к фактическому
  скрипту E9, его конфигурации, зависимостям и данным, точная команда запуска
  и доказательство повторного прогона (владелец ML — Илья).
- INT-05 (#27/PR #59) и API-06 (#22) требуют принятия; независимое ревью
  INT-06 ещё не выполнено.

Закрытый артефакт и данные передаются только разрешённым способом.
Документ не подтверждает совместимость с реальным API заказчика,
воспроизводимость обучения E9 или повторный расчёт событийных метрик.
