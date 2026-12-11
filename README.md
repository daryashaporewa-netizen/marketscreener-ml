# MarketScreener ML

Учебный командный проект: классификация направления временного ряда и воспроизводимый сервис инференса.

**Статус:** организация разработки. **Внутренний дедлайн:** 17 декабря. **Сдача:** 20 декабря 2026, 23:59 МСК.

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

Данные получаем через согласованный закрытый канал; размещаем локально в data/raw. Не публикуем исходные и производные данные, закрытые спецификации, доступы и артефакты без разрешения. Публичность репозитория не отменяет NDA/IP. Python 3.11 — предварительный выбор, команды запуска появятся после реализации. Пока модель не обучена.

## Быстрые ссылки команды
- [Все 34 задачи по ролям и срокам](docs/task-index.md)
- [Как разместить данные локально](data/README.md)
- [Настройка GitHub Projects](docs/kanban.md)
