"""Regression tests for the legacy bugs (H2H orientation, form leakage,
fixture away-GF, Poisson constraint, dd/mm/yy dates, season reset)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from football_predictions.data import parse_dates, split_played_fixtures
from football_predictions.features import build_features
from football_predictions.fixture import build_fixture_features
from football_predictions.markets import score_matrix_markets
from football_predictions.poisson import fit_poisson, poisson_over_prob


def matches(rows):
    """rows: (date, season, home, away, hg, ag) -> played-matches frame."""
    df = pd.DataFrame(rows, columns=["date", "season", "homeTeam", "awayTeam",
                                     "fullTimeHomeGoals", "fullTimeAwayGoals"])
    df["date"] = pd.to_datetime(df["date"])
    df["fullTimeResult"] = np.where(df["fullTimeHomeGoals"] > df["fullTimeAwayGoals"], "H",
                            np.where(df["fullTimeHomeGoals"] == df["fullTimeAwayGoals"], "D", "A"))
    df["league"] = "E0"; df["seasonLabel"] = "x"; df["sourceFile"] = "x.csv"
    return df


def test_date_parsing_ddmmyy_and_yyyy():
    parsed = parse_dates(pd.Series(["16/08/93", "01/01/00", "31/12/2024", "05/08/17"]))
    assert list(parsed.dt.year) == [1993, 2000, 2024, 2017]
    assert parsed.iloc[0].month == 8 and parsed.iloc[0].day == 16  # not swapped to Jan


def test_blank_rows_are_not_fixtures():
    df = matches([
        ("2024-08-10", "2425", "A", "B", 1, 0),
        ("2024-08-17", "2425", "B", "A", 0, 0),
    ])
    blank = pd.DataFrame({c: [None] for c in df.columns})
    blank["date"] = pd.NaT
    df = pd.concat([df, blank], ignore_index=True)
    played, fixtures = split_played_fixtures(df)
    assert len(played) == 2 and len(fixtures) == 0


def test_form_is_shifted_no_leakage():
    feats, _ = build_features(matches([
        ("2024-08-10", "2425", "A", "B", 3, 0),   # A wins big
        ("2024-08-17", "2425", "B", "A", 0, 0),
    ]))
    assert pd.isna(feats.loc[0, "homeFormPoints"])          # no history yet
    assert feats.loc[1, "awayFormPoints"] == 3.0             # A's prior match only
    assert feats.loc[1, "homeFormPoints"] == 0.0
    assert feats.loc[1, "awayFormGF"] == 3.0


def test_season_points_reset_each_season():
    feats, _ = build_features(matches([
        ("2024-08-10", "2425", "A", "B", 1, 0),
        ("2024-08-17", "2425", "B", "A", 1, 0),
        ("2025-08-09", "2526", "A", "B", 2, 0),   # new season: points back to 0
    ]))
    assert feats.loc[1, "homeSeasonPoints"] == 0.0 and feats.loc[1, "awaySeasonPoints"] == 3.0
    assert feats.loc[2, "homeSeasonPoints"] == 0.0 and feats.loc[2, "awaySeasonPoints"] == 0.0


def test_h2h_orientation_by_team_not_venue():
    feats, _ = build_features(matches([
        ("2024-08-10", "2425", "A", "B", 2, 0),   # A wins at home
        ("2024-12-01", "2425", "B", "A", 1, 1),   # return fixture: B is home now
        ("2025-04-01", "2425", "A", "B", 0, 0),
    ]))
    row = feats.loc[1]  # B (home) vs A (away): A won the prior meeting
    assert row["homeWins_h2h"] == 0 and row["awayWins_h2h"] == 1 and row["draws_h2h"] == 0
    row2 = feats.loc[2]
    assert row2["homeWins_h2h"] == 1 and row2["awayWins_h2h"] == 0 and row2["draws_h2h"] == 1


def test_poisson_attack_defence_sum_to_zero():
    rows = []
    teams = ["A", "B", "C", "D"]
    day = pd.Timestamp("2024-08-01")
    for _rep in range(6):
        for h in teams:
            for a in teams:
                if h != a:
                    rows.append((str(day.date()), "2425", h, a, 2 if h < a else 1, 1))
                    day += pd.Timedelta(days=1)
    model = fit_poisson(matches(rows), fit_rho=False)
    assert abs(sum(v[0] for v in model.params.values())) == pytest.approx(0.0, abs=1e-6)
    assert abs(sum(v[1] for v in model.params.values())) == pytest.approx(0.0, abs=1e-6)
    lh, la = model.lambdas("A", "B")
    assert lh > 0 and la > 0


def test_score_matrix_markets_sum_and_lines():
    from football_predictions.poisson import score_matrix

    mat = score_matrix(1.8, 1.1, rho=-0.1)
    assert mat.sum() == pytest.approx(1.0)
    m = score_matrix_markets(mat, ah_line=-0.5)
    assert m["pH_pois"] + m["pD_pois"] + m["pA_pois"] == pytest.approx(1.0)
    assert m["p_ah_push"] == pytest.approx(0.0)  # half line: no push possible
    assert m["p_ah_home_win"] + m["p_ah_push"] + m["p_ah_home_lose"] == pytest.approx(1.0)
    assert poisson_over_prob(2.8, 2.5) > poisson_over_prob(2.8, 3.5)


def test_fixture_away_form_gf_not_swapped():
    feats, ratings = build_features(matches([
        ("2024-08-10", "2425", "X", "TeamA", 0, 3),  # TeamA scores 3 away
        ("2024-08-17", "2425", "TeamA", "X", 0, 1),  # TeamA scores 0 at home
    ]))
    X = build_fixture_features("Other", "TeamA", "2024-08-24", feats, ratings)
    # TeamA's last-5 GF (away rows included) = mean(3, 0) = 1.5
    assert X.loc[0, "awayFormGF"] == pytest.approx(1.5)


def test_shots_form_features_v2():
    df = matches([
        ("2024-08-10", "2425", "A", "B", 1, 0),
        ("2024-08-17", "2425", "B", "A", 0, 2),
    ])
    df["homeShotsOnTarget"] = [5, 2]
    df["awayShotsOnTarget"] = [3, 6]
    feats, _ = build_features(df)
    # Row 2: A's form SOT = its 5 shots on target in match 1; B's = 3 (away).
    assert feats.loc[1, "awayFormSOT"] == 5.0
    assert feats.loc[1, "homeFormSOT"] == 3.0
    assert feats.loc[1, "awayFormSOTA"] == 3.0  # B's shots faced by A in match 1 = B away SOT = 3? (homeShotsOnTarget=5 is A; away faced = 3)


def test_calibration_none_and_sigmoid_paths():
    from football_predictions.models import ModelConfig, _calibrate, make_classifier

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = pd.Series((X["a"] > 0).astype(int))
    base = make_classifier(ModelConfig()).fit(X, y)
    assert _calibrate(base, X, y, "none") is base
    cal = _calibrate(base, X, y, "sigmoid")
    assert cal.predict_proba(X.head(2)).shape == (2, 2)


def test_poisson_half_life_fit_runs():
    rows = []
    day = pd.Timestamp("2020-01-01")
    for rep in range(3):
        for h, a in [("A", "B"), ("B", "A"), ("A", "C"), ("C", "A")]:
            rows.append((str(day.date()), "2021", h, a, 2, 1))
            day += pd.Timedelta(days=30)
    model = fit_poisson(matches(rows), half_life_days=365)
    assert model.lambdas("A", "B")[0] > 0


def test_stacking_oof_lambdas_and_fit():
    from football_predictions.models import ModelConfig, add_oof_lambda_features, fit_models, predict_dataframe

    rows = []
    day = pd.Timestamp("2022-08-01")
    teams = ["A", "B", "C", "D"]
    for rep in range(40):
        for h in teams:
            for a in teams:
                if h != a:
                    rows.append((str(day.date()), "2223", h, a, 2 if h < a else 1, 1))
                    day += pd.Timedelta(days=1)
    feats, _ = build_features(matches(rows))
    aug = add_oof_lambda_features(feats, ModelConfig(stacking=True, n_estimators=30))
    assert (aug["pois_lh"] > 0).all() and (aug["pois_la"] > 0).all()
    assert aug["pois_lh"].notna().all()
    bundle = fit_models(feats, ModelConfig(stacking=True, calibration="sigmoid", n_estimators=30))
    preds = predict_dataframe(bundle, feats.iloc[:5])
    assert np.allclose(preds[["pH", "pD", "pA"]].sum(axis=1), 1.0, atol=1e-6)


def test_reliability_table_and_rps():
    from football_predictions.metrics import compute_metrics, reliability_table

    rng = np.random.default_rng(0)
    n = 300
    p = rng.dirichlet([2, 1, 1], size=n)
    y = np.array([rng.choice(3, p=row) for row in p])
    df = pd.DataFrame({
        "league": "E0", "y_1x2": y, "fullTimeResult": np.array(["H", "D", "A"])[y],
        "pH": p[:, 0], "pD": p[:, 1], "pA": p[:, 2],
        "pH_pois": p[:, 0], "pD_pois": p[:, 1], "pA_pois": p[:, 2],
        "btts": rng.integers(0, 2, n), "p_btts": rng.random(n), "p_btts_pois": rng.random(n),
        "totalGoals": rng.integers(0, 6, n), "tg_reg": rng.random(n) * 3,
        "tg_poisson": rng.random(n) * 3, "top_score_1": "1-1",
        "fullTimeHomeGoals": np.ones(n, dtype=int), "fullTimeAwayGoals": np.ones(n, dtype=int),
    })
    bins = reliability_table(df)
    assert len(bins) > 0 and {"mean_pred", "obs_freq", "n"} <= set(bins.columns)
    assert bins.groupby(["market", "model", "class_label"])["n"].sum().sum() > 0
    m = compute_metrics(df)
    assert ((m["market"] == "1X2") & (m["metric"] == "rps")).any()


def test_fixture_csv_loading_and_aliases(tmp_path):
    from football_predictions.fixture_ingestion import (
        canonical_team,
        load_fixtures_csv,
        validate_fixtures,
    )

    path = tmp_path / "fixtures.csv"
    path.write_text(
        "date,league,home,away,time,ah_line\n"
        "2026-12-20,E0,Manchester City,Chelsea,16:30,-0.5\n"
        "2026-12-21,Premier League,Tottenham Hotspur,Arsenal,,\n"
        "2027-01-03,D1,Bayern Munich,Borussia Dortmund,,\n"
        "2027-01-04,E0,Manchester City,Arsenal,,\n",
        encoding="utf-8",
    )
    df = load_fixtures_csv(path)
    assert list(df["league"]) == ["E0", "E0", "D1", "E0"]
    assert df.loc[0, "ah_line"] == pytest.approx(-0.5)
    assert str(df.loc[2, "date"].date()) == "2027-01-03"  # ISO date not day-first swapped

    known = {"E0": {"Man City", "Chelsea", "Tottenham", "Arsenal"},
             "D1": {"Bayern Munich", "Dortmund"}}
    out, issues = validate_fixtures(df, known)
    assert out.loc[0, "home"] == "Man City"
    assert out.loc[1, "home"] == "Tottenham"
    assert out.loc[2, "away"] == "Dortmund"
    assert any("alias" in i for i in issues)
    # Aliases collapse to one deduped summary line per league, not per fixture.
    alias_issues = [i for i in issues if "alias" in i]
    assert len(alias_issues) == 2  # E0 (2 mappings) + D1 (1 mapping); duplicate Man City row deduped
    assert any(i.startswith("E0: 2 team-name alias(es)") and "'Manchester City' -> 'Man City'" in i
               for i in alias_issues)
    assert any(i.startswith("D1: 1 team-name alias(es)") for i in alias_issues)
    assert canonical_team("Man City", known["E0"]) == ("Man City", "exact", None)
    canon, status, suggestion = canonical_team("Manchster City", known["E0"])
    assert status == "unknown" and suggestion == "Man City"


def test_fixture_csv_rejects_bad_header(tmp_path):
    from football_predictions.fixture_ingestion import load_fixtures_csv

    bad = tmp_path / "bad.csv"
    bad.write_text("date,teams\n2026-01-01,A vs B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        load_fixtures_csv(bad)


def test_model_persistence_roundtrip(tmp_path, monkeypatch):
    from football_predictions.features import FeatureConfig
    from football_predictions.models import ModelConfig, fit_models, predict_dataframe
    from football_predictions.persist import load_league_model, save_league_model

    rows = []
    day = pd.Timestamp("2022-08-01")
    teams = ["A", "B", "C", "D"]
    for _rep in range(40):
        for h in teams:
            for a in teams:
                if h != a:
                    rows.append((str(day.date()), "2223", h, a, 2 if h < a else 1, 1))
                    day += pd.Timedelta(days=1)
    feats, ratings = build_features(matches(rows))
    bundle = fit_models(feats, ModelConfig(calibration="sigmoid", feature_set="v2", blend="none", n_estimators=30))
    dest = tmp_path / "models" / "E0.joblib"
    saved = save_league_model(dest, "E0", bundle, ratings, feats, FeatureConfig())
    loaded = load_league_model(dest)
    assert loaded.trained_through == saved.trained_through == str(feats["date"].max().date())
    assert set(loaded.ratings) == set(ratings)
    preds = predict_dataframe(loaded.bundle, feats.iloc[:3])
    assert np.allclose(preds[["pH", "pD", "pA"]].sum(axis=1), 1.0, atol=1e-6)


def test_mkt_over25_closing_precedence():
    from football_predictions.markets import add_odds_columns

    df = pd.DataFrame({
        "pH": [0.5], "pD": [0.3], "pA": [0.2],
        "odds_avg_close_over25": [3.0], "odds_avg_close_under25": [1.5],   # implied over 1/3
        "odds_avg_over25": [1.5], "odds_avg_under25": [2.5],               # implied over 0.625
    })
    out = add_odds_columns(df)
    assert out.loc[0, "mkt_p_over25"] == pytest.approx(1 / 3)


def _synthetic_feats(rows, teams_sot=True):
    df = matches(rows)
    if teams_sot:
        df["homeShotsOnTarget"] = 4
        df["awayShotsOnTarget"] = 2
    return build_features(df)


def test_score_matrix_total_goals_mode():
    from football_predictions.poisson import score_matrix

    m = score_matrix_markets(score_matrix(1.8, 1.0, rho=0.0))
    assert m["most_likely_total"] == 2  # Poisson(2.8) mode
    assert m["exp_total_goals"] == pytest.approx(2.8, abs=0.05)
    assert 0.15 < m["p_most_likely_total"] < 0.35


def test_predict_fixture_total_goals_fields():
    from football_predictions.fixture import predict_fixture
    from football_predictions.models import ModelConfig, fit_models

    rows = []
    day = pd.Timestamp("2024-08-01")
    teams = ["Man City", "Chelsea", "Arsenal", "Liverpool"]
    for _rep in range(30):
        for h in teams:
            for a in teams:
                if h != a:
                    hg, ag = (2, 1) if h < a else (1, 1)
                    rows.append((str(day.date()), "2425", h, a, hg, ag))
                    day += pd.Timedelta(days=1)
    feats, ratings = _synthetic_feats(rows)
    bundle = fit_models(feats, ModelConfig(calibration="sigmoid", feature_set="v2", blend="none", n_estimators=30))
    out = predict_fixture(bundle, "Manchester City", "Chelsea", "2025-06-01", feats, ratings)
    assert out["exp_total_goals"] is not None and out["exp_total_goals"] > 0
    assert isinstance(out["most_likely_total"], (int, np.integer))
    assert 0 < out["p_most_likely_total"] < 1
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        assert f"p_over{line}" in out and f"pred_over{line}" in out


def test_fixture_asof_no_future_leakage_and_rest_uncapped():
    from football_predictions.fixture import build_fixture_features

    feats, ratings = _synthetic_feats([
        ("2026-01-01", "2526", "A", "B", 5, 0),
        ("2026-01-08", "2526", "B", "A", 0, 4),
        ("2026-01-15", "2526", "A", "B", 0, 3),
    ])
    X = build_fixture_features("A", "B", "2026-01-05", feats, ratings)
    # As-of Jan 5 only the Jan 1 match counts: A won 5-0.
    assert X.loc[0, "homeFormPoints"] == 3.0 and X.loc[0, "homeFormGF"] == 5.0
    X2 = build_fixture_features("A", "B", "2026-04-24", feats, ratings)
    assert X2.loc[0, "homeRestDays"] == 99  # Jan 15 -> Apr 24, uncapped like training


def test_predict_fixture_alias_canonicalisation():
    from football_predictions.fixture import predict_fixture
    from football_predictions.models import ModelConfig, fit_models

    rows = []
    day = pd.Timestamp("2024-08-01")
    teams = ["Man City", "Chelsea", "Arsenal", "Liverpool"]
    for _rep in range(30):
        for h in teams:
            for a in teams:
                if h != a:
                    hg, ag = (2, 1) if h < a else (1, 1)
                    rows.append((str(day.date()), "2425", h, a, hg, ag))
                    day += pd.Timedelta(days=1)
    feats, ratings = _synthetic_feats(rows)
    bundle = fit_models(feats, ModelConfig(calibration="sigmoid", feature_set="v2", blend="none", n_estimators=30))
    short = predict_fixture(bundle, "Man City", "Chelsea", "2025-06-01", feats, ratings)
    long = predict_fixture(bundle, "Manchester City", "Chelsea", "2025-06-01", feats, ratings)
    assert long["pH"] == pytest.approx(short["pH"])
    assert any("aliased" in w for w in long.get("warnings", []))
    unknown = predict_fixture(bundle, "FC Nowhere", "Chelsea", "2025-06-01", feats, ratings)
    assert any("unknown" in w for w in unknown.get("warnings", []))


def test_guardian_parser_sample():
    from football_predictions.guardian_fixtures import parse_fixtures_html

    html = Path(__file__).parent.joinpath("fixtures", "guardian_sample.html").read_text(encoding="utf-8")
    df = parse_fixtures_html(html)
    assert len(df) == 25
    first = df.iloc[0]
    assert str(first["date"]) == "2026-12-20" and first["competition"] == "Premier League"
    assert first["home"] == "Brighton" and first["away"] == "Ipswich" and first["time"] == "14:00"
    assert set(df["competition"]) >= {"Premier League", "Bundesliga", "Serie A", "La Liga"}


def test_guardian_fetch_mapping_dedupe_and_csv_roundtrip(tmp_path):
    from datetime import date

    from football_predictions.fixture_ingestion import load_fixtures_csv
    from football_predictions.guardian_fixtures import fetch_fixtures, write_fixtures_csv

    sample = Path(__file__).parent.joinpath("fixtures", "guardian_sample.html").read_text(encoding="utf-8")
    # Same page returned for every URL: overlapping windows must dedupe.
    fixtures, stats = fetch_fixtures(days=4, start=date(2026, 12, 20), leagues=["E0"],
                                     fetcher=lambda url: sample)
    assert list(fixtures["league"].unique()) == ["E0"]
    assert len(fixtures) == 4  # Premier League rows in the sample
    assert stats["pages_fetched"] == 2
    assert "League Two" in stats["skipped_competitions"]  # unmapped competitions are counted, not kept
    out = write_fixtures_csv(fixtures, tmp_path / "fixtures.csv")
    loaded = load_fixtures_csv(out)
    assert list(loaded["league"]) == ["E0"] * 4
    assert loaded.loc[0, "home"] == "Brighton"
    # Unmodeled rows are retained in stats for listing (not predicted).
    skipped = stats["skipped_fixtures"]
    assert "League Two" in set(skipped["competition"])
    assert "Premier League" not in set(skipped["competition"])
    assert any(str(d) == "2026-12-20" for d in skipped["date"])


def test_today_unmodeled_filter_and_write(tmp_path):
    from datetime import date

    import pandas as pd

    from football_predictions.guardian_fixtures import filter_today_unmodeled, write_today_unmodeled_csv

    skipped = pd.DataFrame([
        {"date": date(2026, 12, 20), "competition": "Europa League", "home": "Fenerbahce", "away": "Roma", "time": "20:00"},
        {"date": date(2026, 12, 21), "competition": "Europa League", "home": "Later", "away": "Team", "time": "20:00"},
    ])
    press_day_rows = filter_today_unmodeled(skipped, date(2026, 12, 20))
    assert list(press_day_rows["home"]) == ["Fenerbahce"]
    assert len(filter_today_unmodeled(skipped, date(2026, 12, 22))) == 0
    path = write_today_unmodeled_csv(skipped, date(2026, 12, 20), tmp_path / "today_unmodeled.csv")
    written = pd.read_csv(path)
    assert list(written["home"]) == ["Fenerbahce"] and list(written["date"]) == ["2026-12-20"]
    # Empty input still writes a header-only file.
    empty_path = write_today_unmodeled_csv(None, date(2026, 12, 20), tmp_path / "empty.csv")
    assert pd.read_csv(empty_path).empty


def test_footystats_parser_sample():
    from football_predictions.footystats_fixtures import parse_fixtures_html

    html = Path(__file__).parent.joinpath("fixtures", "footystats_sample.html").read_text(encoding="utf-8")
    df = parse_fixtures_html(html, "N1")
    assert len(df) >= 1
    first = df.iloc[0]
    assert str(first["date"]) == "2027-05-23" and first["league"] == "N1"
    assert first["home"] == "Sparta Rotterdam" and first["away"] == "Fortuna Sittard"


def test_footystats_fetch_window_and_league_filter():
    from datetime import date

    from football_predictions.footystats_fixtures import fetch_fixtures

    sample = Path(__file__).parent.joinpath("fixtures", "footystats_sample.html").read_text(encoding="utf-8")

    def fake_fetcher(url):
        return sample

    # Sample matches are dated 2027-05-23; a window covering that date keeps them.
    kept, stats = fetch_fixtures(days=7, start=date(2027, 5, 20), leagues=["N1"], fetcher=fake_fetcher)
    assert len(kept) >= 1 and set(kept["league"]) == {"N1"}
    assert stats["pages_fetched"] == 1
    # Outside the window everything is filtered out.
    kept2, _ = fetch_fixtures(days=7, start=date(2026, 12, 9), leagues=["N1"], fetcher=fake_fetcher)
    assert len(kept2) == 0


SAMPLE_ODDS_EVENT = [{
    "id": "abc123", "sport_key": "soccer_epl", "commence_time": "2026-12-20T17:30:00Z",
    "home_team": "Manchester City", "away_team": "Chelsea",
    "bookmakers": [
        {"key": "book1", "markets": [{"key": "h2h", "outcomes": [
            {"name": "Manchester City", "price": 1.80}, {"name": "Chelsea", "price": 4.20},
            {"name": "Draw", "price": 3.60}]}]},
        {"key": "book2", "markets": [{"key": "h2h", "outcomes": [
            {"name": "Manchester City", "price": 1.90}, {"name": "Chelsea", "price": 4.00},
            {"name": "Draw", "price": 3.50}]}]},
    ],
}]


def test_odds_parse_consensus_and_match():
    from football_predictions.odds_api import attach_odds_to_row, parse_odds_response

    df = parse_odds_response(SAMPLE_ODDS_EVENT, "E0")
    assert len(df) == 1
    row = df.iloc[0]
    assert row["date"] == "2026-12-20" and row["odds_median_h"] == pytest.approx(1.85)
    assert row["odds_best_a"] == pytest.approx(4.20) and row["n_bookmakers"] == 2
    out = attach_odds_to_row(
        {"date": "2026-12-20", "league": "E0", "home": "Man City", "away": "Chelsea",
         "pH": 0.50, "pD": 0.30, "pA": 0.20},
        df, {"Man City", "Chelsea"})
    assert out["odds_matched"] is True
    assert out["edge_median_h"] == pytest.approx(0.50 * 1.85 - 1)
    assert out["oddsapi_pH"] == pytest.approx((1 / 1.85) / ((1 / 1.85) + (1 / 3.55) + (1 / 4.10)))


def test_odds_client_quota_guard():
    from football_predictions.odds_api import OddsApiError, OddsClient

    calls = []

    def fake_transport(url, headers):
        calls.append(url)
        return SAMPLE_ODDS_EVENT, {"x-requests-remaining": "0", "x-requests-used": "500"}

    client = OddsClient(api_key="test-key", regions=("eu",), transport=fake_transport)
    first = client.fetch_league("E0")
    assert len(first) == 1 and client.remaining == 0
    with pytest.raises(OddsApiError, match="quota guard"):
        client.fetch_league("E1")
    assert len(calls) == 1  # second call never reached the transport


def test_odds_client_requires_key(monkeypatch):
    import football_predictions.odds_api as odds_api
    from football_predictions.odds_api import OddsApiError, OddsClient

    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    monkeypatch.setattr(odds_api, "_key_from_env_file", lambda: "")
    with pytest.raises(OddsApiError, match="not set"):
        OddsClient().fetch_league("E0")


def test_corners_features_and_regressor():
    from football_predictions.models import ModelConfig, fit_models, predict_dataframe

    rows = []
    day = pd.Timestamp("2024-08-01")
    teams = ["A", "B", "C", "D"]
    for _rep in range(40):
        for h in teams:
            for a in teams:
                if h != a:
                    rows.append((str(day.date()), "2425", h, a, 2 if h < a else 1, 1))
                    day += pd.Timedelta(days=1)
    df = matches(rows)
    df["homeCorners"] = [11, 9, 12, 8] * (len(df) // 4)
    df["awayCorners"] = [8, 10, 7, 9] * (len(df) // 4)
    df["homeShots"] = [14, 12, 15, 11] * (len(df) // 4)
    df["awayShots"] = [10, 12, 9, 11] * (len(df) // 4)
    feats, _ = build_features(df)
    assert feats.loc[1, "homeFormCorners"] == 11.0  # A's corners in match 1
    assert feats.loc[3, "awayFormCorners"] == pytest.approx(32 / 3)  # A away at B: mean of A's 11/9/12 prior home corners
    assert feats.loc[0, "totalCorners"] == 19.0
    bundle = fit_models(feats, ModelConfig(calibration="sigmoid", feature_set="v3", blend="none", n_estimators=30))
    assert getattr(bundle, "reg_corners", None) is not None
    preds = predict_dataframe(bundle, feats.iloc[:3])
    assert (preds["corners_reg"] > 0).all()
    assert 0 < preds.loc[preds.index[0], "p_over9.5_corners"] < 1


def test_fixture_new_season_points_reset():
    feats, ratings = build_features(matches([
        ("2025-04-01", "2425", "A", "B", 1, 0),
        ("2025-04-08", "2425", "B", "A", 1, 0),
    ]))
    X = build_fixture_features("A", "B", "2025-08-16", feats, ratings)  # 2526 season
    assert X.loc[0, "homeSeasonPoints"] == 0.0 and X.loc[0, "awaySeasonPoints"] == 0.0
