# 🤖 MCP Server (Agentic AI Integration)

This directory contains the **Model Context Protocol (MCP)** server for the Store Sales project. It serves as the bridge between Large Language Models (like Claude) and our Dockerized FastAPI machine learning model. 

By implementing this server, we have successfully transitioned our project from a static predictive API to an **Agentic AI system** that can reason, use tools, and execute complex analytical tasks via natural language.

---

## 📁 File Breakdown

*   **`mcp_server.py`**: The Python script that defines the MCP server, exposes the `predict_sales` tool, and handles HTTP requests to the FastAPI container.
*   **`Claude_MCP_Test.pdf`**: Complete visual evidence and transcripts of all 6 agentic test cases, automated reports, and anomaly heatmaps generated via Claude.

---

## 🏗️ Architecture: How it Works

The Agentic workflow relies on a three-tier architecture:

1.  **The Agent (Claude Desktop)**: The user asks a question in plain English. Claude acts as the reasoning engine, determining that it needs to use a tool to answer the question.
2.  **The MCP Server (`mcp_server.py`)**: Claude sends a JSON-RPC request to this Python script. The script unpacks the parameters and acts as a client, making an HTTP request to the API.
3.  **The Model API (Docker)**: The FastAPI container (`http://localhost:8000/predict`) receives the request, loads the LightGBM `.pkl` model, makes the prediction, and returns the result back up the chain.

---

## 🔍 Component Comparison & Relationship: MCP Server vs. Claude vs. Swagger UI

To understand how our system is tested and used, here is the summarized relationship between the three main interfaces:

### Quick Comparison Summary

| Component | What It Is | Primary User | Main Purpose |
| :--- | :--- | :--- | :--- |
| **Swagger UI** | Auto-generated web page (`http://localhost:8000/docs`) from FastAPI | **Humans / Developers** | Manually test and inspect the ML model's REST API (`/predict`) |
| **MCP Server** (`mcp_server.py`) | Python bridge using Model Context Protocol (`MCPServer`) | **AI Agents (Claude)** | Exposes the `/predict` API as a standardized "tool" an AI can call |
| **Claude Desktop** | LLM application acting as the **MCP Client** & reasoning engine | **End Users (via natural language)** | Understands questions, decides to call tools, loops parameters, and generates insights/plots |

### Meaning & Usage of Each Component

#### A. Swagger UI (`http://localhost:8000/docs`)
*   **Meaning:** An interactive documentation interface automatically created by **FastAPI** inside your Docker container (`monitoring/fanuel/api.py`).
*   **Usage:**
    *   Allows a developer to click **"Try it out"**, enter JSON parameters (`store_nbr`, `family`, `onpromotion`, etc.), and see the exact HTTP status (`200 OK`) and prediction.
    *   Acts as the **direct entry point** to your trained LightGBM `.pkl` model.
*   **Limitation:** It only responds to one manual request at a time; it has no reasoning ability, cannot sweep parameters on its own, and requires a human to manually type JSON.

#### B. MCP Server (`monitoring/fanuel/MCP_Server/mcp_server.py`)
*   **Meaning:** A lightweight server built with the **Model Context Protocol (MCP)** SDK (`MCPServer("Store Sales Agent")`).
*   **Usage:**
    *   Defines the `@mcp.tool()` function `predict_sales(...)`.
    *   Reads the inputs from an AI client, packages them into a JSON payload, and sends an HTTP `requests.post()` to `http://localhost:8000/predict`.
    *   Returns the API's JSON result back to the AI client.
*   **Limitation:** It does *not* make decisions. It is just a standardized adapter/translator between the AI protocol (JSON-RPC over stdio) and your web API (HTTP).

#### C. Claude Desktop (Agent / MCP Client)
*   **Meaning:** The LLM application that acts as the **MCP Client** and the **reasoning brain**.
*   **Usage:**
    *   Reads the `claude_desktop_config.json` file to discover the MCP Server and its tool schema.
    *   Takes natural language prompts (e.g., *"Predict sales for Store 1, GROCERY I, with 5 promotions and show a plot"*).
    *   Extracts parameters, asks for **Human-in-the-Loop approval**, executes multiple MCP calls (parameter sweeps), and converts raw numbers into business tables, KPI cards, heatmaps, and charts.

### Architecture Flow

```text
┌─────────────────────┐
│        Human        │
└──────────┬──────────┘
           │
           ├──────────────────────────────┐
           │ (1) Manual JSON Request      │ (2) Natural Language Question
           ▼                              ▼
┌─────────────────────┐        ┌─────────────────────┐
│     Swagger UI      │        │   Claude Desktop    │  <-- MCP Client + Reasoning
│ (localhost:8000/docs│        │  (LLM Agent Brain)  │
└──────────┬──────────┘        └──────────┬──────────┘
           │                              │
           │ HTTP POST /predict           │ MCP (JSON-RPC via stdio)
           │                              ▼
           │                   ┌─────────────────────┐
           │                   │    MCP Server       │  <-- Tool Bridge
           │                   │  (mcp_server.py)    │
           │                   └──────────┬──────────┘
           │                              │
           │                              │ HTTP POST /predict
           ▼                              ▼
┌─────────────────────────────────────────────────────┐
│           FastAPI Docker Container (api.py)         │
│         Loads LightGBM model (lgbm_model.pkl)       │
└─────────────────────────────────────────────────────┘
```
---
## Key Relationship Insights:

1. **Swagger UI and MCP Server talk to the same backend:** Both ultimately send an HTTP `POST` request to `http://localhost:8000/predict` inside your Docker container.
2. **Swagger UI is for Humans; MCP Server is for AI:** If you want to test the model yourself, you open Swagger UI. If you want an AI Agent to use your model autonomously, you connect Claude → MCP Server.
3. **Claude turns a single-prediction API into an analytical assistant:** Swagger UI can only predict one point (e.g., 5 promotions = `4,234.23`). Claude uses the MCP Server to call /`predict` dozens of times in a loop, compares holidays vs. non-holidays, calculates lift (`+14.8%`), builds multi-view reports, and draws heatmaps—something Swagger UI cannot do on its own.
---
## 🧠 Code Explanation (`mcp_server.py`)

The script uses the official Python MCP SDK:
*   **`mcp = MCPServer("Store Sales Agent")`**: Initializes the server.
*   **`@mcp.tool()`**: This decorator tells Claude that this function is an available tool. Claude reads the function signature (type hints, default values, and docstrings) to understand *how* to use it.
*   **`def predict_sales(...)`**: Accepts parameters such as `store_nbr`, `family`, `onpromotion`, and historical averages. If the user doesn't specify a parameter, it falls back to the defaults defined in the code (e.g., `recent_mean_4w=4500.5`).
*   **`requests.post(...)`**: Rather than loading the model directly (which would require the `.pkl` file), it forwards the request to the running Docker API. This ensures we are using the exact same inference pipeline as production.

---

## 🚀 Prerequisites & Setup

Before connecting to Claude, ensure the following are running:

1.  **Docker API**: Ensure your FastAPI container is running in the background.
    ```bash
    docker compose -f docker/fanuel/docker-compose.yml up -d
    ```
2. **Python Dependencies**: Ensure the mcp and requests libraries are installed in your virtual environment.
    ```bash
    source .venv/Scripts/activate
    pip install mcp requests
    ```
   ### 🧪 Step 1: Manual Test (Optional)
      Before linking it to Claude, you can verify the server runs without crashing by executing it directly.
    ```bash
    python monitoring/fanuel/MCP_Server/mcp_server.py
    ```
   (Note: The terminal will appear to hang with a blinking cursor. This is expected; it is waiting for a client to connect. Press Ctrl+C to stop it).
   ### 🔌 Step 2: Connecting to Claude Desktop
      To allow Claude to use this tool, we must update the Claude Desktop configuration file.
      1. Open Claude Desktop.
      2. Go to **Settings -> Developer -> Edit Config** (or manually open `%APPDATA%\Claude\claude_desktop_config.json`).
      3. Add the following JSON configuration. **Important!**, notice the absolute paths pointing to your `.venv` Python and the new `MCP_Server` folder:
      ```bash
         {
        "mcpServers": {
          "store_sales_mlops": {
            "command": "D:\\PythonProject\\store-sales-mlops\\.venv\\Scripts\\python.exe",
            "args": [
              "D:\\PythonProject\\store-sales-mlops\\monitoring\\fanuel\\MCP_Server\\mcp_server.py"
            ]
          }
        }
      }
      ```
      4. Save the file.
      5. **Restart Claude**: Open task-manager and **stop** the processes for Claude. Then re-open the application.
## 🤖 Step 3: Agentic Interaction (The Ultimate Test)

Once Claude is restarted, click the **`+`** button in the chat input. You will see `store_sales_mlops` listed under **Connectors**. Toggle it **ON**.

### 3.1 Human-in-the-Loop (HITL) Security Approval
When you ask Claude:
> *"Can you use the predict_sales tool to predict the sales for Store 1, family GROCERY I, with 5 promotions?"*

Claude displays a **"Needs approval"** prompt. This ensures the user explicitly authorizes local code execution. Click **"Allow once"**.

*(Note: Because only `store_nbr`, `family`, and `onpromotion` were provided, Claude uses the default parameters in `mcp_server.py` and explicitly warns the user that the historical averages are placeholders).*

### 3.2 Multi-Step Parameter Sweeping & Business Analysis
When asked a complex comparative question:
> *"Can you show me all prediction details for GROCERY I, with all promotions on holidays only?"*

**What Claude does autonomously:**
1.  Loops through 8 promotion levels (`0, 1, 2, 3, 5, 10, 20, 50`), making 16 MCP tool calls (8 non-holiday + 8 holiday).
2.  Synthesizes the raw JSON responses into a comparative Markdown table.
3.  Delivers business insights: detects an ~18–20% drop in grocery sales on holidays and diminishing returns on promotions beyond 3 items.

### 3.3 Interactive Visualization & KPI Generation
When asked:
> *"Can you use the predict_sales tool to predict the sales for Store 1, family GROCERY I, with 5 promotions and provide an interactive plot for it?"*

**What Claude does autonomously:**
1.  Sweeps the model across promotion levels `0, 2, 5, 10, 15, 20`.
2.  Generates **KPI summary cards** (Predicted at 5 promos: `4,234.23`, Lift vs. 0 promos: `+14.8%`, Selected point: `5 promos`).
3.  Renders an **interactive line chart** (`Predicted daily sales` vs. `Items on promotion`) with the 5-promotion point highlighted.
4.  Explains the saturation curve (steepest lift from 0 to 2 promotions, flattening between 10 and 15 at `4,304`).

### 3.4 Multi-View Automated Reporting & Heatmap Anomaly Detection
When asked to generate a comprehensive Sales Prediction Report (2017) and a Store × Family Heatmap, Claude orchestrates multi-dimensional sweeps across stores and families and produces:

* **Top 15 Stores Bar Chart:** Ranks stores on predicted BEVERAGES sales (Store 7 leads at `3,725`).
* **Monthly Trend Line Chart:** Tracks store 12 across the year, flagging a `~56%` drop in April (`1,282`) for validation against actuals.
* **Family Mix Bar Chart:** Shows predicted product share for Store 12 (`CELEBRATION` leads at `13.1%`).
* **Promotion Uplift Curve:** Demonstrates that the first 5 promoted items lift sales by `26%`, while the next 45 add only 11 more points.
* **Store × Family Heatmap (10 Stores × 5 Families):** Detects clear operational anomalies—most notably Store 18 (all families `< 350`, BEVERAGES only `41` vs. `3,500+` at top stores) and Store 12's category-specific weakness in BEVERAGES (`1,664`).
### 📄 Evidence & Test Results
For full screenshots and transcripts of all agentic test cases (HITL approval, parameter updates, promotion sweeps, holiday comparisons, interactive plots, 4-view sales reports, and the Store × Family anomaly heatmap), see the **[Claude_MCP_Test_Predictions.pdf](https://github.com/bereket-DS/store-sales-mlops/blob/main/monitoring/fanuel/MCP_Server/Claude_MCP_Test.pdf)** document in this folder.