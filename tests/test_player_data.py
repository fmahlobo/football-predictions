"""Player-strength feature (v4): aggregation, leakage shape, fixture builder."""
import pandas as pd
import pytest

from football_predictions.features import FeatureConfig, build_features
from football_predictions.player_data import parse_stats_payload, team_strengths


def test_parse_stats_payload():
    payload = {"results": [
        {"rating": 7.5, "minutesPlayed": 2000, "appearances": 25, "goals": 5, "assists": 3,
         "expectedGoals": 4.1, "expectedAssists": 2.2,
         "player": {"name": "P One"}, "team": {"name": "Arsenal"}},
        {"rating": None, "minutesPlayed": 90, "player": {"name": "P Two"}, "team": {"name": "Chelsea"}},
        {"rating": 7.0, "minutesPlayed": 100},  # no player/team -> dropped
    ]}
    rows = parse_stats_payload(payload)
    assert len(rows) == 2
    assert rows[0]["player"] == "P One" and rows[0]["minutes"] == 2000 and rows[0]["xG"] == 4.1


def test_team_strengths_minutes_weighted_and_centered():
    stats = pd.DataFrame([
        {"team": "Arsenal", "rating": 8.0, "minutes": 2000},
        {"team": "Arsenal", "rating": 6.0, "minutes": 500},
        {"team": "Chelsea", "rating": 7.0, "minutes": 2000},
        {"team": "Chelsea", "rating": 9.9, "minutes": 100},   # below threshold -> excluded
        {"team": "Liverpool", "rating": 9.0, "minutes": 3000},  # unknown team -> excluded
    ])
    out = team_strengths(stats, {"Arsenal", "Chelsea"})
    # Arsenal weighted mean = (8*2000 + 6*500)/2500 = 7.6; league mean over
    # included players = (16000 + 3000 + 14000)/4500 = 7.333...
    assert out["Arsenal"] == pytest.approx(7.6 - 7.3333333, abs=1e-6)
    assert out["Chelsea"] == pytest.approx(7.0 - 7.3333333, abs=1e-6)
    assert "Liverpool" not in out


def _matches():
    base = {"homeShotsOnTarget": 3, "awayShotsOnTarget": 2}
    rows = []
    for i, (season, home, away) in enumerate([
        ("2425", "Arsenal", "Chelsea"),
        ("2526", "Arsenal", "Chelsea"),
        ("2526", "Chelsea", "Arsenal"),
    ]):
        rows.append({"date": pd.Timestamp(f"202{'4' if i == 0 else '5'}-09-{(i + 1) * 7:02d}"),
                     "season": season, "homeTeam": home, "awayTeam": away,
                     "fullTimeResult": "H", "fullTimeHomeGoals": 2, "fullTimeAwayGoals": 1, **base})
    return pd.DataFrame(rows)


def test_sofascore_name_aliases_resolve():
    """Coverage-audit aliases: SofaScore spellings must map to football-data names."""
    from football_predictions.fixture_ingestion import canonical_team

    cases = {
        "Olympique de Marseille": "Marseille", "LOSC Lille": "Lille",
        "Bayer 04 Leverkusen": "Leverkusen", "1. FC Union Berlin": "Union Berlin",
        "Royale Union Saint-Gilloise": "St. Gilloise", "Deportivo Alavés": "Alaves",
        "Hamburger SV": "Hamburg", "AJ Auxerre": "Auxerre",
    }
    known = set(cases.values())
    for raw, expected in cases.items():
        canon, status, _ = canonical_team(raw, known)
        assert status in ("exact", "alias") and canon == expected, (raw, canon, status)


def test_build_features_player_strength_is_prior_season_keyed():
    # Strength is keyed by the match's own season code with values computed
    # from the PRIOR season upstream; here we just verify the lookup shape:
    # season 2425 rows must not see 2526 strength (no cross-season leakage
    # of the dict's other entry) and missing teams default to 0.
    cfg = FeatureConfig(player_strength={("2526", "Arsenal"): 0.25, ("2526", "Chelsea"): -0.10})
    out, _ = build_features(_matches(), cfg)
    s2425 = out[out["season"] == "2425"].iloc[0]
    assert s2425["homePlayerStrength"] == 0.0 and s2425["awayPlayerStrength"] == 0.0
    s2526 = out[out["season"] == "2526"]
    assert list(s2526["homePlayerStrength"]) == [0.25, -0.10]
    assert list(s2526["playerStrengthDiff"]) == [pytest.approx(0.35), pytest.approx(-0.35)]


def test_build_features_without_player_strength_is_zero():
    out, _ = build_features(_matches(), FeatureConfig())
    assert (out["playerStrengthDiff"] == 0).all()


def test_fixture_features_carry_player_strength():
    from football_predictions.fixture import build_fixture_features

    feats, _ = build_features(_matches(), FeatureConfig(
        player_strength={("2526", "Arsenal"): 0.25, ("2526", "Chelsea"): -0.10}))
    cfg = FeatureConfig(player_strength={("2526", "Arsenal"): 0.25, ("2526", "Chelsea"): -0.10})
    X = build_fixture_features("Arsenal", "Chelsea", pd.Timestamp("2025-10-01"), feats, {}, cfg)
    assert X.iloc[0]["homePlayerStrength"] == pytest.approx(0.25)
    assert X.iloc[0]["awayPlayerStrength"] == pytest.approx(-0.10)
    assert X.iloc[0]["playerStrengthDiff"] == pytest.approx(0.35)
