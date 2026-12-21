# Сервисный образ direction-state API (CPU, Python 3.11, non-root).
#
# Базовый образ закреплён по digest и структура установки (lock -> pip check ->
# non-root) взяты из проверенной сборки роли QA:
#   reports/evidence/doc-02-20261217/docker-build-context/Dockerfile
# Здесь добавлен сервисный слой: COPY кода, EXPOSE, HEALTHCHECK, CMD.
#
# Артефакт модели в образ НЕ копируется (NDA, закрытый канал) — монтируется
# в /work/project/artifacts только для чтения.

FROM python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    TMPDIR=/tmp

WORKDIR /work/project

COPY requirements.lock.txt /tmp/requirements.lock.txt

RUN python -m pip install --no-cache-dir --requirement /tmp/requirements.lock.txt \
    && python -m pip check \
    && python -c "import numpy, pydantic, fastapi, joblib, xgboost; print('deps ok')"

COPY src/ /work/project/src/
COPY configs/ /work/project/configs/
COPY manifests/ /work/project/manifests/
COPY deployment/ /work/project/deployment/

# HOST по умолчанию 127.0.0.1 — из контейнера наружу такой сервер недоступен,
# поэтому в образе он задан явно. STATE_DIR переводится в записи, доступной
# непривилегированному пользователю.
ENV HOST=0.0.0.0 \
    PORT=8080 \
    PREDICTOR_MODE=real \
    ARTIFACT_DIR=/work/project/artifacts \
    MODEL_MANIFEST=/work/project/manifests/model-manifest.json \
    STATE_DIR=/tmp/msc-state

RUN mkdir -p /work/project/artifacts /tmp/msc-state \
    && chown -R 10001:10001 /work/project /tmp/msc-state

USER 10001:10001

EXPOSE 8080

# curl в slim-образе отсутствует, поэтому проверка готовности на python.
# Одна строка: multiline-continuation в HEALTHCHECK зависит от особенностей
# разбора Dockerfile, здесь он не нужен. sys.exit(1) уже даёт ненулевой код.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8080/readyz', timeout=4); sys.exit(0 if r.status==200 else 1)"]

CMD ["python", "-m", "src.service.app"]
