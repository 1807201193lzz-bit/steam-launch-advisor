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

The images are public on Docker Hub, so no build is needed:
`leizhz/steam-advisor-backend:1.0.0` and `leizhz/steam-advisor-frontend:1.0.0`.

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

Without a Gemini key the prediction page still works; the agent and the rules Q&A need the key.
To use MongoDB Atlas instead of the bundled database, set `COMPOSE_MONGODB_URI` in `.env`.

Build the images from source instead of pulling them:

```powershell
docker compose -f docker-compose.yml -f docker-compose.build.yml build
```
