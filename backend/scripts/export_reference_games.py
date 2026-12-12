"""Export the successful games used by the agent's find_similar_games tool.

Reads the notebook's outputs (data/processed/*.parquet, not in git) and writes a small table to
backend/models/reference_games.csv.gz, which is shipped with the backend.
Only games released 2018 or later that met the success definition are kept: they are recent
examples a developer can study. Review counts are shown as an illustration only; they are outcomes and
never model features.

Run from the backend folder:  python -m scripts.export_reference_games
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "backend" / "models" / "reference_games.csv.gz"
FIRST_YEAR = 2018


def main() -> None:
    feats = pd.read_parquet(DATA / "games_features.parquet")
    clean = pd.read_parquet(DATA / "games_clean.parquet",
                            columns=["app_id", "categories", "languages", "total_reviews", "positive_ratio"])
    games = feats.merge(clean, on="app_id", how="left")
    games = games[(games["success"] == 1) & (games["release_year"] >= FIRST_YEAR) & (games["is_software"] == 0)]

    flag_cols = [c for c in games.columns if c.startswith(("genre_", "cat_"))]
    out = pd.DataFrame({
        "app_id": games["app_id"], "name": games["name"], "release_year": games["release_year"],
        "price": games["price"], "n_languages": games["n_languages"], "segment": games["segment"],
        "genres": games["genres"].map(lambda xs: "|".join(xs)),
        "total_reviews": games["total_reviews"], "positive_ratio": games["positive_ratio"].round(3),
    })
    out = pd.concat([out, games[flag_cols].astype("int8")], axis=1)
    out.to_csv(OUT, index=False, compression="gzip")
    print(f"wrote {len(out):,} successful games ({FIRST_YEAR}+) to {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
