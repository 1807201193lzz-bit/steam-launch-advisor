# Steam Indie Launch Advisor

SWE402 Data Mining — Individual Assignment (XMUM, 2026/09)

A full-stack AI application that helps indie game developers plan a Steam launch.
A user describes their game in a web UI; an AI agent predicts its chance of success
with a trained data mining model, retrieves relevant Steamworks guidance through a RAG
pipeline, and produces an actionable launch plan (saved to the database, exported as
PDF / calendar).

## Components

| Component | Tech |
|---|---|
| EDA & data mining | Jupyter, pandas, scikit-learn, mlxtend |
| Predictive model | scikit-learn / LightGBM, SHAP |
| RAG pipeline | Haystack, MongoDB vector search |
| Agent | LangGraph |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | MongoDB |
| Deployment | Docker, Docker Compose, Docker Hub |

## Project structure

```
notebooks/      EDA + model development (Task 2a, 2b)
data/           Raw / processed data (not committed)
docs_corpus/    Cleaned Steamworks documents for RAG
backend/        FastAPI app, model, RAG, agent
frontend/       Streamlit app
docs/           Planning notes, report drafts
```

## Dataset

- Structured: *Steam Games Dataset* by Fronkon Games (MIT licence, 154,221 games, 46 columns).
  Download `games.csv` (~526 MB) from
  https://huggingface.co/datasets/FronkonGames/steam-games-dataset (also on Kaggle)
  and place it at `data/raw/steam_games/games.csv`.
- Documents: 50 Steamworks documentation pages, listed in `docs_corpus/SOURCES.md`.

## Backend API (local development)

```powershell
cd backend
..\.venv\Scripts\python -m pip install -r requirements.txt
..\.venv\Scripts\python -m uvicorn app.main:app --reload     # API docs: http://localhost:8000/docs
..\.venv\Scripts\python -m pytest tests                       # offline tests
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | service status |
| `GET /options` | genres, Steam features, languages and segments the model knows |
| `GET /model/info` | model version, threshold, risk bands, test metrics |
| `POST /predict` | calibrated success probability, risk level, segment, top SHAP factors (also called by the agent's prediction tool over HTTP) |
| `POST /rag/ask` | answer from the Steamworks docs with `[n]` citations (or a refusal) |
| `POST /rag/search` | retrieval only: most relevant documentation excerpts |
| `POST /agent/chat` | agent conversation turn (keep `thread_id` to continue); may ask back for missing details |
| `POST /agent/chat/stream` | completed LangGraph steps as NDJSON followed by the final chat result |
| `GET /services` | database connectivity, vector probe and key configuration |
| `GET /ready` | 503 when search is unavailable or a key is missing. No Gemini call. |
| `POST /agent/confirm` | human-in-the-loop approval: save the plan, create the `.ics` calendar and the PDF report |
| `GET /requests` | log of every prediction and question (MongoDB `requests`), with the caller: `ui`, `agent` or `api` |
| `GET /plans`, `GET /plans/{id}` | saved launch plans (MongoDB) |
| `GET /plans/{id}/calendar.ics`, `GET /plans/{id}/report.pdf` | files created by the agent |

## Frontend (local development)

```powershell
.venv\Scripts\python -m pip install -r frontend\requirements.txt
cd frontend; ..\.venv\Scripts\python -m streamlit run app.py   # http://localhost:8501 (backend must be running)
```

Pages: **Launch agent** (chat, step trace, confirm / reject, downloads), **Evaluate a game** (form → prediction +
SHAP chart, then a strategy simulation: edit scenarios A and B, compare all three via `/predict` in percentage points,
and hand the chosen scenario to the agent, which plans for exactly those details via `POST /agent/chat` with `game`), **Ask about Steam rules** (RAG answers with citations), **History** (saved plans and the request log from MongoDB).
The frontend only talks to the backend over HTTP (`BACKEND_URL`). Its light frosted-glass theme (Instrument Serif /
Instrument Sans) is set in `frontend/.streamlit/config.toml`, which Streamlit reads from the working directory: start
it inside `frontend/`. The page background is chosen with `UI_BACKGROUND`: `sunset` (default, photo in
`frontend/static/`), `dawn` (CSS gradient) or `aurora` (photo).

## Setup & run (Docker)

The public images support Linux AMD64 and ARM64. Docker selects the platform automatically.
`leizhz/steam-advisor-backend:1.2.2` and `leizhz/steam-advisor-frontend:1.2.2`.

1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (a free key from https://aistudio.google.com).
   Keys are only read from the environment; they are never stored in the images.
2. `docker compose up -d`  (first start: about 1–2 minutes)
3. Frontend: http://localhost:8501 · Backend API docs: http://localhost:8000/docs
4. Stop with `docker compose down` (add `-v` to also delete the database volume).

| Container | Image | Role |
|---|---|---|
| `mongodb` | `mongodb/mongodb-atlas-local:8` | launch plans, agent runs (full tool traces), the request log and the documentation vectors (vector search) |
| `backend` | `leizhz/steam-advisor-backend` | FastAPI: model, RAG, agent; on start it loads the pre-computed documentation embeddings from `backend/seed/` into MongoDB (no embedding API calls) |
| `frontend` | `leizhz/steam-advisor-frontend` | Streamlit UI, talks to the backend over HTTP |

For a first launch, check `docker compose ps` and wait for three healthy services.
Docker Desktop must be running with Linux containers. Internet access is needed to download
images and reach Gemini. Ports 8000 and 8501 must be free.

Since 1.1.0, direct Steamworks Q&A (including the agent's rules route) asks Gemini for claims,
source IDs and supporting quotations. The backend verifies each quotation against the
corresponding retrieved passage, ignoring whitespace differences and paired Markdown bold markers.
Invalid evidence triggers one regeneration with the same passages. If validation still fails,
the application withholds the answer. A matched quote proves its origin, not that every
interpretation is correct. Check the linked section before acting.

### Release checks (1.2.2)

The planner checks cited actions in a separate Gemini call and matches each returned quote
to its source. Unsupported actions are omitted. Model experiments can be uncited.
Approval triggers file creation. Both files and the plan are saved together.
During a MongoDB outage the process buffers new records in memory. It retries on the next operation
after five seconds and replays buffered records by ID. Keep the backend running until storage
shows Connected. Restarting before recovery loses unsynced data.

Use `/ready` to check the local index without spending quota. A configured key can still be
invalid or out of quota. Ask a known question in the UI to test Gemini itself.
From `backend/`, run `python -m eval.evaluate_rag --release` with a reachable indexed database
and Gemini key to reproduce the 20-question check. The historical comparison remains separate.

Without a Gemini key the prediction page still works; the agent and the rules Q&A need the key.
To use MongoDB Atlas instead of the bundled database, set `COMPOSE_MONGODB_URI` in `.env`.

Build the images from source instead of pulling them:

```powershell
docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build
```


### Dashboard in 1.2.1

The release calendar stays in English on all three evaluation forms, including when
the browser is set to another language. Select a day or enter YYYY/MM/DD or YYYY-MM-DD.
The video shows both images at 1.2.0. The subsequent 1.2.1 patch changes only
the frontend date picker. That patch left the backend, model and API unchanged.

Run `docker compose up -d` to start the matching frontend and backend with
live agent progress, tabbed plans, comparison charts and Market insights.

Market insights reads aggregate counts from `frontend/views/market.csv.gz`.
Regenerate it with `python backend/scripts/export_market.py` in the notebook environment
after producing `games_clean.parquet`. Each game contributes once to the all-genre totals
and once to each distinct listed genre. Outcome rates are calculated from summed counts.
