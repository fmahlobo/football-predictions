"""Seed-averaged GBMs + venue-split Poisson (gated experiments, off by default)."""
import numpy as np
import pandas as pd

from football_predictions.features import build_features
from football_predictions.models import ModelConfig, fit_models, predict_dataframe
from football_predictions.poisson import fit_poisson


def _toy(n=600):
    rng = np.random.default_rng(0)
    rows = []
    teams = [f"T{i}" for i in range(8)]
    for i in range(n):
        h, a = rng.choice(teams, 2, replace=False)
        hg = int(rng.poisson(1.5)); ag = int(rng.poisson(1.1))
        res = "H" if hg > ag else ("D" if hg == ag else "A")
        rows.append({"date": pd.Timestamp("2022-01-01") + pd.Timedelta(days=int(i)),
                     "season": "2122", "homeTeam": h, "awayTeam": a,
                     "fullTimeResult": res, "fullTimeHomeGoals": hg, "fullTimeAwayGoals": ag,
                     "homeShotsOnTarget": 3, "awayShotsOnTarget": 2,
                     "homeShots": 10, "awayShots": 8, "homeCorners": 5, "awayCorners": 4})
    return pd.DataFrame(rows)


def test_seed_averaged_classifier_behaves():
    df, _ = build_features(_toy())
    bundle = fit_models(df, ModelConfig(calibration="sigmoid", n_estimators=20, n_seeds=3, blend="none"))
    pred = predict_dataframe(bundle, df.head(10))
    assert len(pred) == 10
    probs = pred[["pH", "pD", "pA"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_default_single_seed_unchanged_shape():
    df, _ = build_features(_toy())
    bundle = fit_models(df, ModelConfig(calibration="sigmoid", n_estimators=20, blend="none"))
    pred = predict_dataframe(bundle, df.head(5))
    assert len(pred) == 5


def test_venue_split_poisson_lambdas():
    df = _toy(800)
    m = fit_poisson(df, half_life_days=730.0, venue_split=True)
    assert m.params_home and m.params_away
    lh, la = m.lambdas(df["homeTeam"].iloc[0], df["awayTeam"].iloc[0])
    assert lh > 0 and la > 0
    m2 = fit_poisson(df, half_life_days=730.0, venue_split=False)
    assert m2.params_home is None and m2.params_away is None
