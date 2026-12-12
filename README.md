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
| `POST /predict` | calibrated success probability, risk level, segment, top SHAP factors |
| `POST /rag/ask` | answer from the Steamworks docs with `[n]` citations (or a refusal) |
| `POST /rag/search` | retrieval only: most relevant documentation excerpts |
| `POST /agent/chat` | agent conversation turn (keep `thread_id` to continue); may ask back for missing details |
| `POST /agent/confirm` | human-in-the-loop approval: save the plan, create the `.ics` calendar and the PDF report |
| `GET /plans`, `GET /plans/{id}` | saved launch plans (MongoDB) |
| `GET /plans/{id}/calendar.ics`, `GET /plans/{id}/report.pdf` | files created by the agent |

## Frontend (local development)

```powershell
..\.venv\Scripts\python -m pip install -r frontend\requirements.txt
..\.venv\Scripts\python -m streamlit run frontend\app.py      # http://localhost:8501 (backend must be running)
```

Pages: **Agent** (chat, step trace, confirm / reject, downloads), **Evaluate a game** (form → prediction +
SHAP chart), **Ask about Steam rules** (RAG answers with citations), **Saved plans** (MongoDB history).
The frontend only talks to the backend over HTTP (`BACKEND_URL`).

## Setup & run (Docker)

TODO (Docker Compose instructions will be added).

1. Copy `.env.example` to `.env` and fill in your API key.
2. `docker compose up -d`
3. Frontend: http://localhost:8501 · Backend docs: http://localhost:8000/docs
