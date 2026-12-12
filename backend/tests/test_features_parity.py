"""The backend's feature code must reproduce the notebook's feature table exactly (no training/serving skew).

Uses the notebook's outputs data/processed/games_clean.parquet (raw fields) and games_features.parquet
(features the model was trained on). The data files are not in git, so the test is skipped without them.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.ml.predictor import SuccessPredictor

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
pytestmark = pytest.mark.skipif(not (DATA / "games_features.parquet").exists(), reason="notebook data not available")

N_SAMPLE = 3000


@pytest.fixture(scope="module")
def predictor():
    return SuccessPredictor()


@pytest.fixture(scope="module")
def sample():
    clean = pd.read_parquet(DATA / "games_clean.parquet")
    feats = pd.read_parquet(DATA / "games_features.parquet")
    assert clean["app_id"].is_unique and set(clean["app_id"]) == set(feats["app_id"])
    clean = clean.set_index("app_id").loc[feats["app_id"]].reset_index()   # same row order as the features
    idx = np.random.RandomState(0).choice(len(clean), N_SAMPLE, replace=False)
    return clean.iloc[idx].reset_index(drop=True), feats.iloc[idx].reset_index(drop=True)


def raw_game(clean_row, feat_row) -> dict:
    game = clean_row.to_dict()
    # developer history needs the whole catalogue, so it is taken from the notebook's table
    for col in ("dev_prior_games", "pub_prior_games", "self_published"):
        game[col] = feat_row[col]
    return game


def test_features_match_notebook(predictor, sample):
    clean, feats = sample
    rebuilt = pd.concat([predictor.features(raw_game(clean.iloc[i], feats.iloc[i])) for i in range(len(clean))],
                        ignore_index=True)
    expected = feats[predictor.input_features]
    for col in predictor.input_features:
        np.testing.assert_allclose(rebuilt[col].astype(float), expected[col].astype(float), rtol=0, atol=1e-9,
                                   err_msg=f"feature {col} differs from the notebook")


def test_probabilities_match_model_on_notebook_features(predictor, sample):
    clean, feats = sample
    expected = predictor.model.predict_proba(feats[predictor.input_features].head(300))[:, 1]
    got = [predictor.predict_proba(raw_game(clean.iloc[i], feats.iloc[i])) for i in range(300)]
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_lightgbm_contributions_equal_shap_treeexplainer(predictor, sample):
    shap = pytest.importorskip("shap")
    _, feats = sample
    X = feats[predictor.input_features].head(50)
    Xt = pd.DataFrame(predictor.prep.transform(X), columns=predictor.transformed_names)
    ours = predictor.booster.predict(Xt, pred_contrib=True)[:, :-1]
    theirs = shap.TreeExplainer(predictor.booster).shap_values(Xt)
    theirs = theirs[1] if isinstance(theirs, list) else theirs
    np.testing.assert_allclose(ours, theirs, atol=1e-6)
