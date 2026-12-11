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
- Documents: Steamworks documentation — sources listed in `docs_corpus/SOURCES.md` (TODO)

## Setup & run

TODO (Docker Compose instructions will be added).

1. Copy `.env.example` to `.env` and fill in your API key.
2. `docker compose up -d`
3. Frontend: http://localhost:8501 · Backend docs: http://localhost:8000/docs
