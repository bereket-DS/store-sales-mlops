# The team app image (src/common/api.py) - also used by the RQ worker (src/common/jobs.py).
# Build from the repo root:
#   docker build -f docker/common/Dockerfile -t store-sales-app .
# The image holds the shared code (src/common/) and the libraries. The model is NOT in
# the image: the app downloads the champion from DagsHub at startup, with its owner's
# code packed inside it - so a new champion needs only POST /reload, never a new image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# libraries first: this layer is cached until requirements-app.txt changes
COPY docker/common/requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY src/__init__.py src/__init__.py
COPY src/common/ src/common/

# don't run as root inside the container
# /app/forecast: the served forecast, saved for the worker; /app/jobs: the worker's exports
RUN useradd --create-home --uid 10001 app && mkdir -p /app/forecast /app/jobs \
    && chown app /app/forecast /app/jobs
USER app

EXPOSE 8010
# start-period: at startup the app downloads the champion (~400 MB) and forecasts test.csv
HEALTHCHECK --interval=15s --timeout=3s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=2)"

CMD ["uvicorn", "src.common.api:app", "--host", "0.0.0.0", "--port", "8010", "--no-access-log"]
