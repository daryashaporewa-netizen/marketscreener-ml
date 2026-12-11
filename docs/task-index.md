# Задачи команды

Все 34 задачи созданы. Этот указатель — навигация, актуальный статус хранится в GitHub Issues/Projects. Назначение участников после выбора ролей.

## PM

| Задача | Срок (МСК) | Зависимости |
|---|---|---|
| [#1 PM-01 — Организация репозитория и Kanban](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/1) | 10.12.2026 (МСК) | — |
| [#2 PM-02 — Выбор ролей и согласование интерфейсов](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/2) | 10.12.2026 (МСК) | — |
| [#3 PM-03 — Контроль рисков и интеграции](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/3) | 18.12.2026 (МСК) | PM-02 |
| [#4 PM-04 — Финальная приёмка и сдача](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/4) | 20.12.2026 (МСК) | INT-06, DOC-03, PRES-03 |

## DATA

| Задача | Срок (МСК) | Зависимости |
|---|---|---|
| [#5 DATA-01 — Инвентаризация исходных файлов](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/5) | 11.12.2026 (МСК) | — |
| [#6 DATA-02 — Аудит качества данных и EDA](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/6) | 12.12.2026 (МСК) | DATA-01 |
| [#7 DATA-03 — Правила разметки направления](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/7) | 12.12.2026 (МСК) | DATA-02, ML-01 |
| [#8 DATA-04 — Генератор целевой переменной](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/8) | 13.12.2026 (МСК) | DATA-03 |
| [#9 DATA-05 — Размеченные данные и документация](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/9) | 13.12.2026 (МСК) | DATA-04 |

## ML

| Задача | Срок (МСК) | Зависимости |
|---|---|---|
| [#10 ML-01 — Методология временной валидации](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/10) | 11.12.2026 (МСК) | — |
| [#11 ML-02 — Причинные признаки и тесты](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/11) | 12.12.2026 (МСК) | PM-02 |
| [#12 ML-03 — Временное разбиение и purge](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/12) | 13.12.2026 (МСК) | ML-01, DATA-03 |
| [#13 ML-04 — Majority и rule-based baseline](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/13) | 14.12.2026 (МСК) | DATA-05, ML-03 |
| [#14 ML-05 — Обучение и выбор модели](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/14) | 14.12.2026 (МСК) | DATA-05, ML-02, ML-03 |
| [#15 ML-06 — Финальная оценка и анализ ошибок](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/15) | 15.12.2026 (МСК) | ML-04, ML-05 |
| [#16 ML-07 — Артефакт модели и model card](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/16) | 15.12.2026 (МСК) | ML-06 |

## API

| Задача | Срок (МСК) | Зависимости |
|---|---|---|
| [#17 API-01 — Входной контракт и структура сервиса](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/17) | 11.12.2026 (МСК) | PM-02 |
| [#18 API-02 — Валидация готового окна](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/18) | 12.12.2026 (МСК) | API-01 |
| [#19 API-03 — Неготовые, устаревшие и ошибочные окна](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/19) | 13.12.2026 (МСК) | API-02 |
| [#20 API-04 — Mock-сервис, health и readiness](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/20) | 14.12.2026 (МСК) | #17 |
| [#21 API-05 — Подключение реальной модели](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/21) | 16.12.2026 (МСК) | #16, #19, API-04 |
| [#22 API-06 — Тесты сервиса и инструкция](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/22) | 17.12.2026 (МСК) | API-05 |

## INT

| Задача | Срок (МСК) | Зависимости |
|---|---|---|
| [#23 INT-01 — Выходной контракт и fixtures](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/23) | 11.12.2026 (МСК) | #2 |
| [#24 INT-02 — Mock-источник и получатель](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/24) | 12.12.2026 (МСК) | INT-01 |
| [#25 INT-03 — Транспорт и идемпотентность](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/25) | 14.12.2026 (МСК) | #24 |
| [#26 INT-04 — Retry, состояние и логирование](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/26) | 15.12.2026 (МСК) | #25 |
| [#27 INT-05 — Сквозной тест с моделью](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/27) | 16.12.2026 (МСК) | #21, #26 |
| [#28 INT-06 — Воспроизводимость на CPU](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/28) | 17.12.2026 (МСК) | #27, #22 |

## DOC

| Задача | Срок (МСК) | Зависимости |
|---|---|---|
| [#29 DOC-01 — Матрица требований](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/29) | 12.12.2026 (МСК) | — |
| [#30 DOC-02 — Независимая проверка комплектности](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/30) | 18.12.2026 (МСК) | #28, #29 |
| [#31 DOC-03 — Единый итоговый документ](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/31) | 19.12.2026 (МСК) | #30 |

## PRES

| Задача | Срок (МСК) | Зависимости |
|---|---|---|
| [#32 PRES-01 — Бизнес-задача и структура защиты](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/32) | 13.12.2026 (МСК) | — |
| [#33 PRES-02 — Визуализации и презентация](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/33) | 18.12.2026 (МСК) | #15, #27, #32 |
| [#34 PRES-03 — Питч и репетиция](https://github.com/daryashaporewa-netizen/marketscreener-ml/issues/34) | 19.12.2026 (МСК) | #33 |
