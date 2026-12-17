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
    && python -c "import numpy, pydantic, pytest; print('numpy=' + numpy.__version__); print('pydantic=' + pydantic.__version__); print('pytest=' + pytest.__version__)"

USER 10001:10001

CMD ["python", "--version"]