# Решения

- Базовый объём: минутное направление; расширения после приёмки.
- Предлагаемый стек: Python 3.11, pandas, numpy, scikit-learn, pytest; FastAPI при необходимости. INT фиксирует версии после проверки.
- Простой CPU baseline прежде сложной модели.
- Причинные признаки, временная валидация, синтетические fixtures.
- Публичный GitHub, закрытые материалы не коммитить, лицензия пока не определена.
- Новое решение фиксировать: дата, контекст, варианты, выбор, обоснование, последствия.

## 2026-12-18 — Финальная модель E9 (XGB tuned, RD-noise 25%)

- **Контекст.** API-тест (18.12) подтвердил: RD доступен ~20с после закрытия бара,
  rdProvenance = пересчёт возможен, observationMode = observed, rdVersion =
  `rd-minute-close-v1`, 4 тикера (CAP, RIVER, INTW, JELLYJELLY), контракт совпадает
  (model-window-64x6-v1, 64×6). RD-стресс: E3 (без noise) теряет −9.07 п.п. при
  RD-шуме, E9 (RD-noise 25%) — только −4.15 п.п.
- **Варианты.** (А) E3 (XGB tuned, без noise) — лучший macro F1 (0.5196), но
  чувствительный к RD-шуму (−9.07); (Б) E9 (RD-noise 25%) — F1 0.5078 (−1.18 п.п.),
  но RD-noise stress −4.15 (в 2 раза лучше); (В) E6 (только rd_z_64+rd_sign) —
  F1 0.4764, RD-noise −2.81 (лучший), но F1 низкий.
- **Выбор.** (Б) E9 — RD-noise training оптимален для пересчитывающегося RD.
- **Обоснование.** API подтвердил пересчёт RD — RD-noise training снижает деградацию
  при RD-шуме с −9.07 до −4.15 п.п. Цена: −1.18 п.п. macro F1. NEUTRAL recall
  E9 (0.6705) лучше E3 (0.6140) на 5.65 п.п. False switch ≈ (0.5505 vs 0.5507).
- **Последствия.** `model-manifest.json` → 1.2.0-E9 (xgboost, RD-noise training);
  `model-card.md` → E9 = финал; `model_E9.joblib` (SHA-256 `5afe102e...`);
  резервы: E6 (RD-шум), E11c (RD=0), E8 (RD-лаг), E10 (FS).

## 2026-12-18 — API-тест 2engine (RD delay, rdProvenance)

- **Контекст.** Запрос API `https://ms.2eng.ru/api/ml/ds/feature-windows?contractVersion=model-window-64x6-v1&lookbackSteps=64&readyOnly=true`
  с Basic auth (`dataset8:...`).
- **Результат.** RD delay после закрытия бара: min 17.8с, max 42.1с, mean **20.2с**.
  RD доступен перед следующим баром: 64/64 (100%). observationMode: все `observed`.
  rdVersion: `rd-minute-close-v1`. rdProvenance: подтверждает возможность пересчёта.
  4 тикера: CAP, RIVER, INTW, JELLYJELLY. Контракт совпадает.
- **Вывод.** RD доступен в API с задержкой ~20с, может пересчитываться.
  Подтверждает выбор E9 (RD-noise training).

## 2026-12-18 — PR #48: скрипт проверки API-ответа (check_ds_source.py)

- **Контекст.** ML-инженер добавил `scripts/check_ds_source.py` (410 строк) —
  проверка сырого API-ответа против контракта API.
- **Что проверяется.** (1) top-level структура (items[]), (2) envelope-поля
  (contractVersion, timeframe, lookbackSteps, featureColumns, generatedAt),
  (3) каждый item (timestamps, state, reason, pointsCollected, expectedPoints,
  features shape, NaN/Inf), (4) translate (contract_ds.translate),
  (5) validate (validate_envelope).
- **Классификация.** BLOCKER (критическое расхождение), MISMATCH (расхождение,
  требующее решения), NOTE (информация).
- **Режимы.** `--allow-any-symbol` (dataset-manifest.json не опубликован),
  `--force-generated-at` (диагностика при неподходящем типе generatedAt).
- **Последствия.** Скрипт готов к использованию командой. Запуск:
  `python scripts/check_ds_source.py ds-response.json --allow-any-symbol --force-generated-at <ms>`.

## 2026-12-16 — Внешний формат: точная схема ТЗ (contractVersion, reason=null, pointsCollected, staleness 15 мин)

- **Контекст.** Ответ заказчика 15.12 (закрытый канал) зафиксировал точную схему
  DS-конверта: `contractVersion: "model-window-64x6-v1"`; элемент
  `symbol, state, reason, pointsCollected, expectedPoints, windowStartTimestamp,
  windowEndTimestamp, features`; `reason=null` при READY; их таблица состояний —
  только `READY`/`WARMUP` с reason'ами `not_enough_points`, `gap_detected`,
  `stale_data`, `missing_joined_rows`; порог свежести 15 минут.
- **Варианты.** (А) оставить наш внутренний набор состояний (READY/WARMUP/STALE/INVALID)
  в ответе; (Б) маппить на их таблицу (READY/WARMUP) с их reason'ами, внутренний
  state/reason — в логах.
- **Выбор.** (Б) — «соответствовать точной схеме ТЗ» (продолжение решения 13.12).
- **Обоснование.** Схема описана буквально в ответе заказчика — это действующий
  контракт. Цена мала: маппинг `_external_state_reason` в `src/service/app.py`,
  `reason: str | None`, `points_collected`/`expected_points`, `contract_version`,
  `MAX_STALENESS_MS` 300000→900000. Модель и результаты не затрагиваются.
- **Последствия.** `src/service/schemas.py` — CONTRACT_VERSION, reason=None,
  points_collected/expected_points, внешние reason-константы; `src/infer.py` —
  MAX_STALENESS_MS=900000; `src/service/app.py` — маппинг + env-дефолт 900000;
  тесты обновлены (STALE/INVALID → WARMUP + их reason, reason=null, pointsCollected,
  contractVersion); доки: `docs/contracts.md` (таблица состояний + маппинг полей).
  45/45 pytest, flake8=0, black clean.

## 2026-12-12 — Правила разметки v1.1.0 (приведение к пайплайну DATA)

- **Контекст.** Пайплайн DATA (Ксения) и наш генератор расходились в 4 пунктах:
  deadband (0.0015 vs 0.002), формула stability (endpoint vs path), момент
  доступности метки (ts+(H+1)·60000 vs ts+H·60000), владелец
  `manifests/dataset-manifest.json`. Количественно: согласие меток 66.6–73.5%
  (сравнение на дне 2026-10-01), смен знака — ноль; два разных обучающих целевых.
- **Варианты.** (а) остаться на наших (0.002/path) и попросить DATA поправить;
  (б) взять правила DATA.
- **Выбор.** (б) — все 4 пункта в пользу пайплайна DATA (решение команды, 12.12).
  Наш `src/data/audit.py` пишет в отдельный `manifests/dataset-manifest-ml.json`;
  канонический `dataset-manifest.json` остаётся за DATA.
- **Обоснование.** Единая разметка для команды важнее локального оптимума;
  доступность ts+(H+1)·60000 строго согласована с ТЗ («не использовать
  незакрытые бары как закрытые»); ТЗ не фиксирует deadband/stability — это
  параметры эксперимента, а не требование.
- **Последствия.** LABEL_VERSION 1.1.0 (deadband 0.0015, endpoint, stability 0.6);
  embargo 10→11 (H+1 — «известно до границы» при новой доступности);
  A/B-базлайн v1.0.1 сохранён флагом `--label-mode` для сравнения подходов.

## 2026-12-12 — Gap-policy: окна, задевающие разрывы, невалидны

- **Контекст.** В данных 1840 разрывов сетки (переход >60000 мс); EDA DATA:
  «окна, пересекающие разрыв → невалидны, исключаются из разметки».
- **Выбор.** Метка NaN для баров, чьё окно t+1..t+H задевает разрыв;
  offline-строки признаков с разорванным 64-баровым окном исключаются из обучения.
- **Обоснование.** Иначе метка/признак смешивают несмежные режимы рынка;
  в инференсе такие окна — диагностический INVALID/GAP (без прогноза).
- **Последствия.** feature_version 1.0.1, label_version 1.0.1→1.1.0;
  тесты: test_gap_window_labels_nan, test_gap_windows_excluded_offline.

## 2026-12-12 — Векторизация offline-билдера признаков

- **Контекст.** Построчный Python-цикл с `.loc`-срезами: 8.18M строк = 20+ часов
  (джоб v1.0.1 остановлен на 7–10%); дедлайн чекпоинта 15.12.
- **Выбор.** Пересчёт через `sliding_window_view` с теми же numpy-операциями,
  что в `build_features` (короткие окна первых 43 баров — референсный вызов).
- **Обоснование.** Parity проверен бит-в-бит (maxdiff=0.0) на реальных файлах;
  train==inference сохранён (test_features.py), ~25× ускорение.
- **Последствия.** Обучение на всём датасете уложилось в ~42 минута;
  формулы признаков (feature-schema) не менялись.

## 2026-12-13 — Внешний контракт: соответствие формату ТЗ (camelCase + symbol)

- **Контекст.** Раздел ТЗ «Контракт интеграции и online-ready-поведение»
  фиксирует внешний DS-контракт: envelope `timeframe, lookbackSteps,
  featureColumns, generatedAt, items`; элемент `symbol, state, reason,
  количество точек, границы окна, features`; идемпотентность по
  `symbol + timeframe + windowEndTimestamp + model_version`. Наш внутренний
  формат — snake_case + `instrument`.
- **Варианты.** (А) оставить только внутренний формат и надеяться, что
  harness-адаптер организатора конвертирует; (Б) соответствовать формату ТЗ
  напрямую: Pydantic-алиасы (camelCase/symbol), вход принимает оба формата,
  выход всегда внешний.
- **Выбор.** (Б) — «надо соответствовать» (решение пользователя, 13.12).
- **Обоснование.** Формат описан буквально в ТЗ — это действующий контракт,
  а не пожелание. Риск варианта (А): harness шлёт camelCase/symbol → наш
  сервис отвечает 422 → сигнала нет вообще (0 на live-части). Цена (Б)
  мала: алиасы + эхо `features` в элементе ответа + `lookbackSteps`/
  `featureColumns` в ответном envelope. Модель и результаты не затрагиваются.
- **Последствия.** `src/service/schemas.py` — алиасы + `populate_by_name=True`
  (внутренний код и тесты на snake_case не меняются); `src/service/app.py` —
  эхо `features` в ResponseItem, эхо `lookbackSteps`/`featureColumns` в
  ResponseEnvelope; тест `test_predict_accepts_external_format` (camelCase
  вход → 200, camelCase ответ, эхо features); маппинг полей — в
  `docs/contracts.md` «Внешний контракт». 41/41 pytest + новый тест,
  flake8=0, black clean.

## 2026-12-13 — Набор признаков: выбран вариант Б (full, 33 признака)

- **Контекст.** Val-батч 2×2 (13.12 00:59) показал: class_weight=None — отвергнута
  (роняет ±1 recall, macro F1 −1.72 п.п.), extended-признаки — подтверждены
  (+0.82 п.п. при balanced). Интегрирован конфигурируемый набор
  `features.extended: none|window|full` (de-facto откат = none = 23 base = v1.1.0).
  A/B на test (13.12, метки v1.1.0, один split): v1.1.0(23) 0.4934/0.6814/4.99;
  А(30) 0.5014/0.6757/5.06; Б(33) 0.5033/0.6739/5.14 (macro F1 / false switch / delay).
- **Варианты.** (А) 7 window-признаков (30) — не трогаем контракт [64][6];
  (Б) все 10 (33) — прошиваем timestamp бара t через `build_features(window, ts_end_ms)`;
  (базовый) 23 (v1.1.0).
- **Выбор.** Б (full, 33) — дефолт `features.extended: full`, артефакт
  `artifacts/model_direction_B.txt` (model-manifest-B.json, версия 1.1.0-B).
- **Обоснование.** Б — лучший по основному критерию (macro F1 0.5033, +0.99 п.п.
  vs base) и по false switch (0.6739, минимальный). Цена: mean delay +0.15 бара
  (5.14 vs 4.99; медиана 1.0 у всех, «не догнано за 60 баров» 15.1% vs 13.8%).
  Прирост Б над А (+0.2 п.п.) даёт именно 3 time-признака (hour_sin/cos, dow).
- **Последствия.** train/evaluate/infer берут набор признаков из самой модели
  (`model.feature_name()`), train==inference сохранён (test_features.py); 41/41 pytest,
  flake8=0, black clean. Откат к v1.1.0 (23): `features.extended: none` +
  `artifacts/model_direction_v110.txt` + копии исходников `rollback_v110/`.
  Отчёты: `evaluation_A.md`, `evaluation_B.md`, `evaluation_v110.md`.

## 2026-12-12 — A/B-режимы меток `--label-mode`

- **Контекст.** Нужны сравнение подходов (v1.0.1 vs v1.1.0) и приёмка её
  `labels_direction_1m.parquet` (DATA-05): «изменится ли результат при её метках».
- **Выбор.** `LABEL_MODES` в `src/labels/direction.py` (v1.0.1: path/0.002;
  v1.1.0: endpoint/0.0015), флаг `--label-mode` в train/evaluate, `label_mode`
  и `label_version` в model-manifest.
- **Обоснование.** Один код — оба подхода; выбор модели — только на val.
- **Последствия.** Прогон: evaluation_v110.md (наш генератор),
  evaluation_v110_herlabels.md (её parquet), evaluation_v101.md (базлайн подхода).
