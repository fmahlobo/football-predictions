"""Tier-1 v5 features: recency/venue/shot-quality/congestion/PPG + MOV Elo."""
import numpy as np
import pandas as pd
import pytest

from football_predictions.features import FeatureConfig, _mov_multiplier, build_features
from football_predictions.fixture import build_fixture_features


def _matches():
    base = {"homeShotsOnTarget": 3, "awayShotsOnTarget": 2, "homeShots": 10, "awayShots": 8}
    rows = []
    results = [("2425", "Arsenal", "Chelsea", "H", 2, 0),
               ("2425", "Liverpool", "Arsenal", "A", 0, 1),
               ("2526", "Arsenal", "Chelsea", "D", 1, 1),
               ("2526", "Chelsea", "Arsenal", "H", 2, 1)]
    for i, (season, home, away, res, hg, ag) in enumerate(results):
        rows.append({"date": pd.Timestamp(f"202{'4' if i < 2 else '5'}-09-{(i + 1) * 5:02d}"),
                     "season": season, "homeTeam": home, "awayTeam": away,
                     "fullTimeResult": res, "fullTimeHomeGoals": hg, "fullTimeAwayGoals": ag, **base})
    return pd.DataFrame(rows)


def test_v5_columns_exist_and_no_leakage():
    out, _ = build_features(_matches(), FeatureConfig())
    for col in ["homeRecencyPoints", "awayRecencyPoints", "sotShotsDiff",
                "homeVenuePoints", "awayVenueGF", "congestionDiff", "seasonPPGDiff"]:
        assert col in out.columns
    # Shot-quality ratio from last-5 means (pre-match only): Arsenal's two
    # prior matches average SOT 2.5 (3 at home + 2 away at Liverpool) over
    # shots 9.0 ((10+8)/2).
    assert out.iloc[2]["homeFormSOTShotsRatio"] == pytest.approx(2.5 / 9)
    # First match has no history: recency/venue are NaN, congestion 0.
    assert np.isnan(out.iloc[0]["homeRecencyPoints"])
    assert out.iloc[0]["homeCongestion14"] == 0.0


def test_mov_multiplier_values():
    assert _mov_multiplier(1) == 1.0
    assert _mov_multiplier(-2) == pytest.approx(1.5)
    assert _mov_multiplier(5) == pytest.approx(2.1)
    assert _mov_multiplier(9) == pytest.approx(2.4)  # capped


def test_mov_elo_moves_more_on_big_wins():
    df = _matches()
    o1, _ = build_features(df, FeatureConfig())
    o2, _ = build_features(df, FeatureConfig(mov_k=True))
    # Match 0 is a 2-0 win: MOV Elo post-match ratings move further.
    assert abs(o2.iloc[0]["homeEloPost"] - 1500) > abs(o1.iloc[0]["homeEloPost"] - 1500)


def test_fixture_features_mirror_v5():
    feats, _ = build_features(_matches(), FeatureConfig())
    X = build_fixture_features("Arsenal", "Chelsea", pd.Timestamp("2025-10-01"), feats, {}, FeatureConfig())
    for col in ["homeRecencyPoints", "sotShotsDiff", "homeVenuePoints",
                "congestionDiff", "seasonPPGDiff", "homeSeasonPPG"]:
        assert col in X.columns
    # Recency points for Arsenal: last match (Chelsea 2-1 Arsenal, away loss) weighted highest.
    assert X.iloc[0]["homeRecencyPoints"] < 3.0
