"""Prediction ledger, Guardian results parsing, and hybrid cross-league predictions."""

from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest


def _ledger_row(**kw):
    row = {"date": "2026-12-20", "time": "20:00", "league": "E0", "competition": "Premier League",
           "home": "Arsenal", "away": "Chelsea", "source": "model", "tier": "modeled",
           "model_kind": "gb", "trained_through": "2026-12-06", "prediction_made_at": "",
           "pH": 0.6, "pD": 0.25, "pA": 0.15, "model_pH": 0.6, "model_pD": 0.25, "model_pA": 0.15,
           "pred_1x2": "H", "conf_1x2": 0.6, "p_btts": 0.5, "top_score_1": "2-1",
           "exp_total_goals": 3.0}
    row.update(kw)
    return row


def test_league_one_is_modeled_e2():
    from football_predictions.config import LEAGUES
    from football_predictions.guardian_fixtures import GUARDIAN_LEAGUES

    assert LEAGUES["E2"] == "League One"
    assert GUARDIAN_LEAGUES["league one"] == "E2"


def test_build_backtest_history(tmp_path):
    from football_predictions.prediction_log import build_backtest_history, read_ledger

    clean = tmp_path / "clean-data"
    clean.mkdir()
    (clean / "predictions.csv").write_text(
        "date,league,leagueName,homeTeam,awayTeam,time,pH,pD,pA,pH_pois,fullTimeHomeGoals,fullTimeAwayGoals,fullTimeResult,pred_1x2,conf_1x2,p_btts,top_score_1,exp_total_goals\n"
        "2021-01-01,E0,Premier League,Arsenal,Chelsea,15:00,0.6,0.25,0.15,0.55,2,1,H,H,0.6,0.55,2-1,3.1\n"
        "2021-01-02,E0,Premier League,Liverpool,Man City,15:00,0.4,0.3,0.3,0.35,0,0,D,H,0.4,0.45,1-1,2.4\n",
        encoding="utf-8")
    n = build_backtest_history(clean)
    assert n == 2
    arch = read_ledger(clean / "backtest_history.csv")
    assert list(arch["source"]) == ["backtest", "backtest"]
    assert list(arch["actual_outcome"]) == ["H", "D"]
    assert arch.loc[0, "home"] == "Arsenal" and arch.loc[0, "p_btts"] == pytest.approx(0.55)


def test_refresh_current_season_forces_current(tmp_path, monkeypatch):
    import football_predictions.download as dl

    seen = []
    monkeypatch.setattr(dl, "download_season",
                        lambda div, season, root, force=False: seen.append((div, season, force)) or Path("x.csv"))
    dl.refresh_current_season(["E0"], tmp_path, today=date(2026, 12, 11))
    assert seen == [("E0", "2627", True)]


def test_run_settle_refreshes_and_evaluates(tmp_path, monkeypatch):
    import football_predictions.download as dl
    import football_predictions.prediction_log as pl
    from football_predictions.web import _run_settle

    calls = []
    monkeypatch.setattr(dl, "refresh_current_season", lambda divs, root: calls.append(list(divs)) or {})
    monkeypatch.setattr(pl, "backfill_results", lambda path, data_root: 4)
    rc = _run_settle(tmp_path, tmp_path / "soccer-data", tmp_path / "clean-data")
    assert rc == 0 and calls and "E0" in calls[0] and "E2" in calls[0]
    assert (tmp_path / "clean-data" / "prediction_evaluation.csv").exists()


def test_append_predictions_dedupes_and_refuses_late(tmp_path):
    from football_predictions.prediction_log import append_predictions, read_ledger

    path = tmp_path / "prediction_log.csv"
    now = datetime(2026, 12, 20, 12, 0)
    rows = pd.DataFrame([
        _ledger_row(),                                            # future kickoff -> appended
        _ledger_row(),                                            # duplicate -> skipped
        _ledger_row(home="Liverpool", away="Man City", time="10:00"),  # already kicked off -> refused
        _ledger_row(date="2026-12-19", home="Spurs", away="Everton"),  # yesterday -> refused
    ])
    appended, skipped = append_predictions(rows, path, now=now)
    assert appended == 1 and skipped == 3
    first = read_ledger(path)
    assert len(first) == 1 and first.loc[0, "home"] == "Arsenal"
    assert first.loc[0, "prediction_made_at"]  # timestamp stamped
    appended2, skipped2 = append_predictions(rows.iloc[[0]], path, now=now)
    assert appended2 == 0 and skipped2 == 1  # re-press never duplicates


def _write_e0_file(root: Path, matches):
    div_dir = root / "E0"
    div_dir.mkdir(parents=True, exist_ok=True)
    lines = ["Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,B365H,B365D,B365A"]
    for d, h, a, hg, ag in matches:
        res = "H" if hg > ag else ("A" if ag > hg else "D")
        lines.append(f"E0,{d},15:00,{h},{a},{hg},{ag},{res},0,0,D,2.0,3.0,4.0")
    (div_dir / "2627.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_backfill_domestic_results_and_evaluate(tmp_path):
    from football_predictions.prediction_log import append_predictions, backfill_results, evaluate_ledger, read_ledger

    data_root = tmp_path / "soccer-data"
    _write_e0_file(data_root, [
        ("19/12/2026", "Arsenal", "Chelsea", 2, 1),
        ("19/12/2026", "Liverpool", "Man City", 0, 0),
    ])
    path = tmp_path / "prediction_log.csv"
    rows = pd.DataFrame([
        _ledger_row(date="2026-12-19", time="15:00"),
        _ledger_row(date="2026-12-19", time="15:00", home="Liverpool", away="Man City"),
    ])
    append_predictions(rows, path, now=datetime(2026, 12, 19, 12, 0))

    settled = backfill_results(path, data_root, today=date(2026, 12, 20))
    assert settled == 2
    ledger = read_ledger(path)
    assert list(ledger["actual_outcome"]) == ["H", "D"]
    assert list(ledger["actual_home_goals"].astype(float)) == [2.0, 0.0]

    summary = evaluate_ledger(path)
    all_row = summary[summary["league"] == "ALL"].iloc[0]
    assert all_row["n_settled"] == 2
    assert all_row["accuracy"] == pytest.approx(0.5)  # H pick right, H pick wrong on the draw
    import math as _math
    assert all_row["logloss"] == pytest.approx(-(_math.log(0.6) + _math.log(0.25)) / 2)
    assert all_row["rps"] == pytest.approx(0.2825)  # squared cum-prob diffs: (0.1825 + 0.3825) / 2
    assert all_row["btts_logloss"] == pytest.approx(0.6931471805599453)  # p=0.5 both ways
    assert (summary[summary["league"] == "E0"].iloc[0]["n_settled"]) == 2


def test_evaluate_ledger_empty(tmp_path):
    from football_predictions.prediction_log import evaluate_ledger

    summary = evaluate_ledger(tmp_path / "missing.csv")
    assert len(summary) == 1 and summary.iloc[0]["n_predictions"] == 0 and summary.iloc[0]["n_settled"] == 0


def test_guardian_results_parser_and_date_filter():
    from football_predictions.guardian_fixtures import fetch_results_for_date, parse_results_html, results_page_url

    assert results_page_url(date(2026, 12, 10)) == "https://www.theguardian.com/football/results/2026/Dec/10"

    sample = Path(__file__).parent.joinpath("fixtures", "guardian_results_sample.html").read_text(encoding="utf-8")
    parsed = parse_results_html(sample)
    # 2 FT rows on 9 Dec (unplayed Liverpool row skipped), 1 on 8 Dec.
    assert len(parsed) == 3
    by_date = fetch_results_for_date(date(2026, 12, 9), fetcher=lambda url: sample)
    assert len(by_date) == 2
    arsenal = by_date[by_date["home"] == "Arsenal"].iloc[0]
    assert arsenal["competition"] == "Champions League"
    assert arsenal["home_goals"] == 2 and arsenal["away_goals"] == 1


def _write_league_file(root: Path, code: str, teams: list[str]):
    div_dir = root / code
    div_dir.mkdir(parents=True, exist_ok=True)
    lines = ["Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,B365H,B365D,B365A"]
    day = date(2026, 8, 1)
    n = 0
    for _round in range(3):
        for hi, home in enumerate(teams):
            for ai, away in enumerate(teams):
                if hi == ai:
                    continue
                hg = 2 if hi < 2 else 1
                ag = 1 if hi < 2 else 2
                res = "H" if hg > ag else "A"
                d = day + timedelta(days=n)
                lines.append(f"{code},{d.strftime('%d/%m/%Y')},15:00,{home},{away},{hg},{ag},{res},0,0,D,2.0,3.0,4.0")
                n += 1
    (div_dir / "2627.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_canonical_bristol_rovers_not_bristol_city():
    from football_predictions.fixture_ingestion import canonical_team

    known = {"Bristol City", "Bristol Rvs", "Doncaster", "Leicester"}
    assert canonical_team("Bristol Rovers", known) == ("Bristol Rvs", "alias", None)
    assert canonical_team("Doncaster Rovers", known) == ("Doncaster", "alias", None)
    assert canonical_team("Leicester City", known) == ("Leicester", "alias", None)


def test_hybrid_tiers_and_market_blend(tmp_path):
    from football_predictions.hybrid import build_ratings, predict_hybrid

    data_root = tmp_path / "soccer-data"
    _write_league_file(data_root, "E0", ["Arsenal", "Liverpool", "Chelsea", "Man City"])
    _write_league_file(data_root, "SC0", ["Celtic", "Rangers", "Hearts", "Aberdeen"])
    ratings = build_ratings(data_root)
    assert ratings["team_ratings"]["Arsenal"][0] == "E0"
    assert ratings["team_ratings"]["Celtic"][0] == "SC0"

    tier_a = predict_hybrid("Arsenal", "Liverpool", ratings)
    assert tier_a["tier"] == "A" and tier_a["pH"] > 0 and tier_a["pred_1x2"] in "HDA"
    tier_b = predict_hybrid("Arsenal", "Celtic", ratings)
    assert tier_b["tier"] == "B" and tier_b["pH"] > 0
    tier_c = predict_hybrid("Arsenal", "Unknown FC", ratings)
    assert tier_c["tier"] == "C" and pd.isna(tier_c["pH"])

    blended = predict_hybrid("Arsenal", "Liverpool", ratings, market_probs=(0.2, 0.3, 0.5))
    assert blended["pA"] == pytest.approx(0.7 * tier_a["model_pA"] + 0.3 * 0.5, rel=1e-6)
    assert blended["probs_source"] == "model+market"


def test_hybrid_predictions_df_and_ledger_rows(tmp_path):
    from football_predictions.hybrid import hybrid_predictions_for_fixtures, ledger_rows_from_hybrid

    data_root = tmp_path / "soccer-data"
    _write_league_file(data_root, "E0", ["Arsenal", "Liverpool", "Chelsea", "Man City"])
    _write_league_file(data_root, "SC0", ["Celtic", "Rangers", "Hearts", "Aberdeen"])
    fixtures = pd.DataFrame([
        {"date": date(2026, 12, 20), "competition": "Europa League", "home": "Arsenal",
         "away": "Celtic", "time": "20:00"},
        {"date": date(2026, 12, 20), "competition": "Conference League", "home": "Unknown FC",
         "away": "Celtic", "time": "20:00"},
    ])
    out = hybrid_predictions_for_fixtures(fixtures, data_root, ensure_data=False)
    assert list(out["tier"]) == ["B", "C"]
    ledger = ledger_rows_from_hybrid(out)
    assert list(ledger["league"]) == ["UEL", "UECL"]
    assert list(ledger["source"]) == ["hybrid", "hybrid"]
    assert ledger.loc[0, "pH"] > 0 and pd.isna(ledger.loc[1, "pH"])
