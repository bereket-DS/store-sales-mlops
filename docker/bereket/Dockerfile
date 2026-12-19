# Forecast API image (src/bereket/api.py) - also used by the RQ worker (src/bereket/jobs.py).
# Build from the repo root:
#   docker build -f docker/bereket/Dockerfile -t bereket-api .
# The image holds only code + libraries. The forecast and the drift reference are
# mounted read-only at run time (see docker-compose.yml), so a new forecast does
# not need a new image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# libraries first: this layer is cached until requirements-api.txt changes
COPY docker/bereket/requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY src/__init__.py src/__init__.py
COPY src/common/__init__.py src/common/observability.py src/common/
COPY src/bereket/__init__.py src/bereket/api.py src/bereket/jobs.py src/bereket/

# don't run as root inside the container
# /app/jobs: where the worker writes exports (a named volume copies this owner)
RUN useradd --create-home --uid 10001 app && mkdir -p /app/jobs && chown app /app/jobs
USER app

EXPOSE 8010
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=2)"

CMD ["uvicorn", "src.bereket.api:app", "--host", "0.0.0.0", "--port", "8010", "--no-access-log"]
