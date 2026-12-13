"""Multibet engine: leg generation, profiles, combination math."""

import pytest

from football_predictions.multibets import build_multibets, candidate_legs


def _row(home, away, pH, p_btts, exp_total, odds_h=2.0, **kw):
    row = {"date": "2026-12-20", "time": "15:00", "league": "E0", "competition": "Premier League",
           "home": home, "away": away, "tier": "modeled", "source": "model",
           "pH": pH, "pD": 0.25, "pA": round(1 - pH - 0.25, 4), "pred_1x2": "H" if pH >= 0.4 else "A",
           "p_btts": p_btts, "exp_total_goals": exp_total,
           "odds_median_h": odds_h, "odds_median_d": 3.2, "odds_median_a": 3.8}
    row.update(kw)
    return row


ROWS = [
    _row("Arsenal", "Chelsea", 0.70, 0.62, 3.1),
    _row("Liverpool", "Man City", 0.35, 0.55, 2.9, odds_h=2.8),
    _row("Spurs", "Everton", 0.55, 0.45, 1.9, odds_h=2.2),
    _row("Newcastle", "Villa", 0.45, 0.75, 3.4, odds_h=2.4),
]


def test_candidate_legs_one_per_market_per_fixture():
    legs = candidate_legs(ROWS)
    assert len(legs) == 12  # 4 fixtures x (1X2 + BTTS + Totals)
    arsenal_1x2 = [l for l in legs if l["home"] == "Arsenal" and l["market"] == "1x2"][0]
    assert arsenal_1x2["selection"] == "Home win" and arsenal_1x2["prob"] == pytest.approx(0.70)
    assert arsenal_1x2["edge"] == pytest.approx(0.70 * 2.0 - 1)
    totals = [l for l in legs if l["home"] == "Spurs" and l["market"] == "totals"][0]
    assert totals["selection"] == "Under 2.5 goals"  # exp 2.2 -> P(over) < .5


def test_finished_fixtures_excluded():
    rows = ROWS + [_row("Done", "Dusted", 0.8, 0.8, 3.0, actual_score="2-0")]
    legs = candidate_legs(rows)
    assert all(l["home"] != "Done" for l in legs)


def test_safe_profile_probability_threshold_and_distinct_fixtures():
    result = build_multibets(ROWS, profile="safe", n_legs=2)
    assert result["suggestions"]
    for s in result["suggestions"]:
        assert all(leg["prob"] >= 0.65 for leg in s["legs"])
        fixtures = {(leg["home"], leg["away"]) for leg in s["legs"]}
        assert len(fixtures) == len(s["legs"])  # never two legs on the same match


def test_value_profile_ev_math():
    result = build_multibets(ROWS, profile="value", n_legs=2)
    assert result["suggestions"]
    top = result["suggestions"][0]
    # Top EV pair must be the two highest-edge 1X2 legs (Arsenal .2, Spurs .21 -> EV-ordered)
    assert top["ev"] is not None and top["combined_odds"] is not None
    expected_prob = 1.0
    expected_odds = 1.0
    for leg in top["legs"]:
        expected_prob *= leg["prob"]
        expected_odds *= leg["odds"]
    assert top["combined_prob"] == pytest.approx(expected_prob)
    assert top["combined_odds"] == pytest.approx(expected_odds)
    assert top["ev"] == pytest.approx(expected_prob * expected_odds - 1)
    assert all(leg["edge"] is not None and leg["edge"] >= 0.03 for leg in top["legs"])


def test_leg_count_clamped_to_2_to_10():
    assert build_multibets(ROWS, profile="balanced", n_legs=99)["n_legs"] == 10
    assert build_multibets(ROWS, profile="balanced", n_legs=1)["n_legs"] == 2


def test_many_legs_greedy_path():
    rows = [_row(f"Home{i}", f"Away{i}", 0.75 - i * 0.02, 0.6, 3.0) for i in range(12)]
    result = build_multibets(rows, profile="balanced", n_legs=7)
    assert result["suggestions"]
    top = result["suggestions"][0]
    assert top["n_legs"] == 7
    assert len({(l["home"], l["away"]) for l in top["legs"]}) == 7


def test_balanced_respects_market_cap():
    result = build_multibets(ROWS, profile="balanced", n_legs=3)
    for s in result["suggestions"]:
        markets = [leg["market"] for leg in s["legs"]]
        assert max(markets.count(m) for m in set(markets)) <= 2
