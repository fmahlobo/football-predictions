"""SofaScore pool ratings: standings parsing + aggregate rating math."""
import pandas as pd
import pytest

from football_predictions.sofascore_pool import aggregate_ratings, parse_standings_payload


def test_parse_standings_payload():
    payload = {"standings": [{"rows": [
        {"team": {"name": "GNK Dinamo Zagreb"}, "matches": 36, "scoresFor": 80, "scoresAgainst": 30},
        {"team": {"name": "HNK Hajduk Split"}, "matches": 36, "scoresFor": 55, "scoresAgainst": 40},
        {"matches": 36},  # no team -> dropped
    ]}]}
    rows = parse_standings_payload(payload)
    assert rows[0] == {"team": "GNK Dinamo Zagreb", "matches": 36.0, "gf": 80.0, "ga": 30.0}
    assert len(rows) == 2


def _df(rows):
    return pd.DataFrame(rows, columns=["team", "matches", "gf", "ga"])


def test_aggregate_ratings_signs_and_shrinkage():
    strong = _df([("Strong", 30, 60, 20), ("Mid", 30, 35, 35), ("Weak", 30, 15, 55)])
    one_season = _df([("Newcomer", 30, 60, 20), ("Mid", 30, 35, 35), ("Weak", 30, 15, 55)])
    out = aggregate_ratings([("XXX", 2024, strong, 1.0), ("XXX", 2023, one_season, 0.8)])
    # Strong attack + tight defence; weak the opposite.
    assert out["Strong"][1] > 0 and out["Strong"][2] < 0
    assert out["Weak"][1] < 0 and out["Weak"][2] > 0
    assert out["Strong"][0] == "XXX"
    # Newcomer (one season) is shrunk toward zero vs Strong (two seasons)?
    # Same per-match rates but less weight -> |rating| smaller.
    assert abs(out["Newcomer"][1]) < abs(out["Strong"][1])
    assert abs(out["Newcomer"][2]) < abs(out["Strong"][2])


def test_aggregate_ratings_average_team_near_zero():
    df = _df([("A", 30, 40, 40), ("B", 30, 40, 40)])
    out = aggregate_ratings([("YYY", 2024, df, 1.0)])
    assert out["A"][1] == pytest.approx(0.0, abs=0.05)
    assert out["A"][2] == pytest.approx(0.0, abs=0.05)
