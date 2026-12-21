#!/usr/bin/env bash
# Запуск сервиса инференса на Linux/macOS.
# Эквивалент deployment/run.ps1. Шаги: venv -> зависимости -> .env -> сервис.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${REPO_ROOT}/.venv"
PY="${VENV_DIR}/bin/python"

if [ ! -x "$PY" ]; then
    echo "создание venv: ${VENV_DIR}"
    python3 -m venv "$VENV_DIR"
fi

echo "установка зависимостей: requirements.lock.txt"
"$PY" -m pip install --disable-pip-version-check --no-cache-dir -r requirements.lock.txt

"$PY" -m pip check

if [ -n "${1:-}" ]; then
    ENV_FILE="$1"
    if [ ! -f "$ENV_FILE" ]; then
        echo "файл окружения не найден: ${ENV_FILE}" >&2
        exit 1
    fi
    echo "загрузка окружения: ${ENV_FILE}"
    set -a
    # shellcheck disable=SC1090
    . "$ENV_FILE"
    set +a
fi

echo "запуск сервиса: python -m src.service.app"
exec "$PY" -m src.service.app
