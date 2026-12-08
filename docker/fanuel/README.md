# 🐳 Docker Setup for MLOps Pipeline

This directory contains the containerization setup for the Store Sales forecasting project. It includes a custom `Dockerfile` for the machine learning API and a `docker-compose.yml` file that orchestrates the entire observability stack (API, Prometheus, Grafana, and Loki).

---

## 📁 File Breakdown

### 1. `Dockerfile`
Defines the custom image for the FastAPI machine learning service.
*   **Base Image:** Uses `python:3.11-slim` for a lightweight environment.
*   **System Dependencies:** Installs `libgomp1`, which is a critical system requirement for running **LightGBM** efficiently.
*   **Dependencies:** Copies and installs all required Python packages from `requirements.txt`.
*   **Execution:** By default, it is configured to run `python -m src.fanuel.train` when started.

### 2. `docker-compose.yml`
Orchestrates four interconnected services to provide a complete MLOps environment:

1.  **`api`**: Builds the custom image from the `Dockerfile`. It runs the FastAPI application via `uvicorn`, exposing port `8000`. It mounts the local `models/` directory so the API can access the trained LightGBM `.pkl` file, and loads DagsHub credentials from the `.env` file.
2.  **`prometheus`**: Pulls the official Prometheus image. It is configured (via `prometheus.yml`) to scrape metrics from the `api` service and exposes port `9090`.
3.  **`grafana`**: Pulls the official Grafana image. It exposes port `3000` for visualization. **Crucially, it auto-provisions:**
    *   Data Sources (`datasources.yml`): Automatically connects to Prometheus and Loki.
    *   Dashboards (`dashboards.yml` & `grafana_dashboard.json`): Automatically loads the 5-panel ML monitoring dashboard on startup.
4.  **`loki`**: Pulls the official Loki image to aggregate logs from the API. It exposes port `3100`.

---

## 🚀 How to Run the Stack

Ensure you have **Docker Desktop** installed and running. From the root of the repository, execute the following command:
```bash
docker compose -f docker/fanuel/docker-compose.yml up -d --build

```
## 🛑 How to Stop the Stack

To stop and remove all containers defined in the Compose file, run:

```bash
docker compose -f docker/fanuel/docker-compose.yml down

```
## 🌐 Accessing the Services

Once the containers are running, you can access the services at the following URLs:

| Service | URL | Description |
| :--- | :--- | :--- |
| **FastAPI (Swagger UI)** | [http://localhost:8000/docs](http://localhost:8000/docs) | Test live predictions from the LightGBM model. |
| **Grafana** | [http://localhost:3000](http://localhost:3000) | View the ML monitoring dashboard (Login: `admin` / `admin`). |
| **Prometheus** | [http://localhost:9090](http://localhost:9090) | View raw ML metrics and scrape targets. |
| **Loki** | `http://localhost:3100` | Backend log aggregation (accessed via Grafana). |