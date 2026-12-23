"""Web dashboard tests: pages render from seeded CSVs, jobs are single-flight."""

import threading
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from football_predictions.web import create_app


def _seed(root: Path) -> None:
    clean = root / "clean-data"
    (clean / "phase5").mkdir(parents=True)
    future1 = (date.today() + timedelta(days=3)).isoformat()
    future2 = (date.today() + timedelta(days=4)).isoformat()
    past = (date.today() - timedelta(days=2)).isoformat()
    pd.DataFrame([
        {"date": past, "league": "E0", "home": "PastTeam", "away": "OldTeam", "time": "15:00",
         "pH": 0.4, "pD": 0.3, "pA": 0.3, "pred_1x2": "H", "conf_1x2": 0.4,
         "p_btts": 0.5, "pred_btts": "BTTS", "tg_reg": 2.5, "tg_poisson": 2.5,
         "top_score_1": "1-1", "p_top_score_1": 0.12,
         "odds_matched": False},
        {"date": future1, "league": "E0", "home": "Arsenal", "away": "Chelsea", "time": "16:30",
         "pH": 0.58, "pD": 0.23, "pA": 0.19, "pred_1x2": "H", "conf_1x2": 0.58,
         "p_btts": 0.56, "pred_btts": "BTTS", "tg_reg": 3.1, "tg_poisson": 2.9,
         "top_score_1": "1-0", "p_top_score_1": 0.11,
         "odds_median_h": 2.0, "odds_median_d": 3.4, "odds_median_a": 3.8,
         "odds_best_h": 2.2, "odds_best_d": 3.6, "odds_best_a": 4.1,
         "edge_median_h": 0.16, "edge_median_d": -0.22, "edge_median_a": -0.28,
         "edge_best_h": 0.28, "edge_best_d": -0.17, "edge_best_a": -0.22,
         "odds_matched": True},
        {"date": future2, "league": "E0", "home": "Man City", "away": "Liverpool", "time": "",
         "pH": 0.53, "pD": 0.24, "pA": 0.23, "pred_1x2": "H", "conf_1x2": 0.53,
         "p_btts": 0.58, "pred_btts": "BTTS", "tg_reg": 3.0, "tg_poisson": 3.1,
         "top_score_1": "1-1", "p_top_score_1": 0.10,
         "odds_median_h": 1.9, "odds_median_d": 3.5, "odds_median_a": 4.0,
         "odds_best_h": 2.0, "odds_best_d": 3.7, "odds_best_a": 4.2,
         "edge_median_h": 0.01, "edge_median_d": -0.16, "edge_median_a": -0.08,
         "edge_best_h": 0.06, "edge_best_d": -0.11, "edge_best_a": -0.03,
         "odds_matched": True},
    ]).to_csv(clean / "fixture_predictions.csv", index=False)
    data_root = root / "soccer-data"
    data_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"date": date.today().isoformat(), "competition": "Europa League", "home": "TodayTeam",
         "away": "OtherTeam", "time": "20:00"},
        {"date": past, "competition": "League One", "home": "StaleTeam", "away": "OldTeam", "time": "19:45"},
    ]).to_csv(data_root / "today_unmodeled.csv", index=False)
    pd.DataFrame([
        {"date": past, "time": "15:00", "league": "E0", "competition": "Premier League",
         "home": "Arsenal", "away": "Chelsea", "source": "model", "tier": "modeled",
         "pH": 0.6, "pD": 0.25, "pA": 0.15, "model_pH": 0.6, "model_pD": 0.25, "model_pA": 0.15,
         "pred_1x2": "H", "conf_1x2": 0.6, "p_btts": 0.5, "exp_total_goals": 3.0,
         "actual_home_goals": 2, "actual_away_goals": 1, "actual_outcome": "H"},
    ]).to_csv(root / "prediction_log.csv", index=False)
    pd.DataFrame([
        {"league": "ALL", "market": "1X2", "model": "gbm", "metric": "log_loss", "value": 1.0043, "n": 21592},
        {"league": "ALL", "market": "1X2", "model": "market_avg_mixed", "metric": "log_loss", "value": 0.9727, "n": 21592},
    ]).to_csv(clean / "metrics.csv", index=False)
    pd.DataFrame([
        {"league": "ALL", "market": "1X2", "model": "gbm", "metric": "log_loss", "value": 1.1751, "n": 21592},
    ]).to_csv(clean / "phase5" / "baseline_phase3_snapshot.csv", index=False)
    pd.DataFrame([
        {"league": "ALL", "market": "1X2", "model": "gbm", "class_label": "H",
         "bin_lo": 0.5, "bin_hi": 0.6, "n": 1000, "mean_pred": 0.55, "obs_freq": 0.57},
        {"league": "ALL", "market": "1X2", "model": "gbm", "class_label": "H",
         "bin_lo": 0.6, "bin_hi": 0.7, "n": 500, "mean_pred": 0.65, "obs_freq": 0.63},
    ]).to_csv(clean / "reliability_bins.csv", index=False)


@pytest.fixture()
def client(tmp_path):
    _seed(tmp_path)
    runners = {"fetch_predict": lambda log: 0, "train": lambda log: 0, "overnight": lambda log: 0}
    app = create_app(root=tmp_path, runners=runners)
    return TestClient(app)


def test_serve_dirs_anchor_to_project_root(tmp_path, monkeypatch):
    from football_predictions.cli import _serve_dirs

    monkeypatch.chdir(tmp_path)  # any other working directory
    root, clean_dir, data_root, models_dir = _serve_dirs(None, None, None)
    assert root.name == "football-predictions"
    assert clean_dir == root / "clean-data" and clean_dir.is_absolute()
    assert data_root == root / "soccer-data" and models_dir == root / "models"
    # Explicit args stay as given (cwd-relative by design).
    _, c2, d2, m2 = _serve_dirs("out", "data-x", "models-y")
    assert (c2, d2, m2) == (Path("out"), Path("data-x"), Path("models-y"))


def test_fetch_window_anchors_to_press_day():
    from football_predictions.web import _fetch_window

    start, end = _fetch_window(date(2026, 12, 20))
    assert start == date(2026, 12, 20)  # day 1 = press day, inclusive
    assert end == date(2026, 12, 26)  # 7-day window


def test_run_fetch_predict_uses_press_day(tmp_path, monkeypatch):
    import football_predictions.footystats_fixtures as fs_mod
    import football_predictions.guardian_fixtures as g_mod
    import football_predictions.odds_api as odds_mod
    import football_predictions.web as web_mod
    from football_predictions.web import _run_fetch_predict

    # Press day must be in the future relative to the wall clock: the ledger
    # refuses late (already-kicked-off) rows, so a fixed past date rots.
    from datetime import datetime as _dt

    press = _dt.now().date() + timedelta(days=2)
    captured = {}

    def fake_g(days=7, start=None, leagues=None, fetcher=None):
        captured["guardian"] = (days, start)
        skipped = pd.DataFrame([
            {"date": press, "competition": "Europa League", "home": "EuropaTeam", "away": "Rival", "time": "20:00"},
            {"date": press + timedelta(days=2), "competition": "Europa League", "home": "LaterTeam",
             "away": "Rival", "time": "20:00"},
        ])
        return pd.DataFrame([
            {"date": press, "league": "E0", "home": "Arsenal", "away": "Chelsea", "time": "16:30"},
            {"date": press - timedelta(days=1), "league": "E0", "home": "Stale", "away": "Old", "time": "15:00"},
        ]), {"skipped_fixtures": skipped}

    def fake_fs(days=7, start=None, leagues=None, fetcher=None):
        captured["footystats"] = (days, start)
        return pd.DataFrame(columns=["date", "league", "home", "away", "time"]), {}

    predicted = {}

    def fake_predict(target, data_root, models_dir, clean_dir, odds_source=False):
        predicted["target"] = target
        predicted["odds_source"] = odds_source
        return pd.DataFrame(), []

    class NoKeyClient:
        api_key = ""
        remaining = None

    import football_predictions.hybrid as hybrid_mod

    def fake_hybrid(fixtures, data_root, odds_client=None):
        out = fixtures.copy()
        out["tier"] = "B"
        out["home_canonical"] = out["home"]; out["away_canonical"] = out["away"]
        out["home_league"] = "E0"; out["away_league"] = "SC0"
        out["pH"] = 0.5; out["pD"] = 0.3; out["pA"] = 0.2
        out["model_pH"] = 0.5; out["model_pD"] = 0.3; out["model_pA"] = 0.2
        out["pred_1x2"] = "H"; out["conf_1x2"] = 0.5; out["p_btts"] = 0.4
        out["top_score_1"] = "1-0"; out["exp_total_goals"] = 2.8
        out["lambda_home"] = 1.6; out["lambda_away"] = 1.2; out["probs_source"] = "model"
        return out

    monkeypatch.setattr(g_mod, "fetch_fixtures", fake_g)
    monkeypatch.setattr(fs_mod, "fetch_fixtures", fake_fs)
    monkeypatch.setattr(web_mod, "predict_fixtures_file", fake_predict)
    monkeypatch.setattr(odds_mod, "OddsClient", NoKeyClient)
    monkeypatch.setattr(hybrid_mod, "hybrid_predictions_for_fixtures", fake_hybrid)

    rc = _run_fetch_predict(tmp_path / "soccer-data", tmp_path / "models",
                            tmp_path / "clean-data", press)
    assert rc == 0
    assert captured == {"guardian": (7, press), "footystats": (7, press)}
    written = pd.read_csv(tmp_path / "soccer-data" / "fixtures.csv")
    assert list(written["home"]) == ["Arsenal"]  # press-day kept, pre-press row dropped
    assert predicted["odds_source"] is False  # no key -> unpriced, still predicted
    unmodeled = pd.read_csv(tmp_path / "soccer-data" / "today_unmodeled.csv")
    assert list(unmodeled["home"]) == ["EuropaTeam"]  # press-day unmodeled kept, later-day row excluded
    assert list(unmodeled["competition"]) == ["Europa League"]
    assert list(unmodeled["tier"]) == ["B"] and list(unmodeled["pH"]) == [0.5]  # hybrid enrichment written back
    ledger = pd.read_csv(tmp_path / "prediction_log.csv")
    assert list(ledger["source"]) == ["hybrid"] and list(ledger["league"]) == ["UEL"]
    assert list(ledger["home"]) == ["EuropaTeam"]


def test_jobs_disabled_read_only_mode(tmp_path):
    _seed(tmp_path)
    runners = {"fetch_predict": lambda log: 0, "train": lambda log: 0, "overnight": lambda log: 0}
    c = TestClient(create_app(root=tmp_path, runners=runners, jobs_enabled=False))
    page = c.get("/")
    assert page.status_code == 200
    assert "Read-only deployed snapshot" in page.text
    assert 'id="job-poll"' not in page.text  # no job polling script in read-only mode
    assert "Fetch + predict (7 days from today" not in page.text
    assert c.post("/api/jobs/fetch-predict").status_code == 405
    assert c.post("/jobs/fetch-predict", follow_redirects=False).status_code == 405
    assert c.post("/api/jobs/settle").status_code == 405


def test_visitor_stats_and_dashboard_display(tmp_path, monkeypatch):
    import football_predictions.web as web_mod

    _seed(tmp_path)
    monkeypatch.setenv("VERCEL_TOKEN", "fake-token")
    monkeypatch.setenv("VERCEL_PROJECT_ID", "prj_test")
    monkeypatch.setenv("VERCEL_TEAM_ID", "team_test")
    calls = []

    def fake_transport(url, headers):
        calls.append((url, headers))
        return {"data": {"visitors": 7, "pageviews": 19}}

    web_mod._VISITOR_CACHE.update({"at": 0.0, "data": None, "set": False})
    try:
        stats = web_mod.visitor_stats(tmp_path, transport=fake_transport)
        assert stats == {"visitors": 7, "pageviews": 19, "days": 30}
        assert "projectId=prj_test" in calls[0][0] and "teamId=team_test" in calls[0][0]
        assert calls[0][1]["Authorization"] == "Bearer fake-token"
        # Second call is served from the 5-minute cache (no extra API call).
        assert web_mod.visitor_stats(tmp_path, transport=fake_transport) == stats
        assert len(calls) == 1

        monkeypatch.setattr(web_mod, "_fetch_vercel_json", fake_transport)
        web_mod._VISITOR_CACHE.update({"at": 0.0, "data": None, "set": False})
        runners = {"fetch_predict": lambda log: 0, "train": lambda log: 0, "overnight": lambda log: 0}
        c = TestClient(create_app(root=tmp_path, runners=runners, analytics_enabled=True))
        page = c.get("/")
        assert page.status_code == 200
        assert "Visitors (last 30 days): <strong>7</strong>" in page.text
        assert "/_vercel/insights/script.js" in page.text
        data = c.get("/api/visitors").json()
        assert data["configured"] is True and data["visitors"] == 7 and data["pageviews"] == 19
    finally:
        web_mod._VISITOR_CACHE.update({"at": 0.0, "data": None, "set": False})


def test_history_page_and_api(client, tmp_path):
    page = client.get("/history")
    assert page.status_code == 200
    assert "Past predictions vs actual results" in page.text
    assert "Arsenal" in page.text and "2-1" in page.text and "✓ Hit" in page.text
    filtered = client.get("/history?league=UEL")
    assert "Arsenal" not in filtered.text
    data = client.get("/api/history?settled=true").json()
    assert data["settled"] == 1 and data["total"] == 1
    assert data["rows"][0]["actual_score"] == "2-1" and data["rows"][0]["hit_1x2"] is True
    # Bet-type filters: seed row predicted H (hit), BTTS No at p=0.5 (actual Yes -> miss),
    # expected 3.0 goals Over 2.5 (actual 3 -> hit).
    btts = client.get("/api/history?market=btts&outcome=no&settled=true").json()
    assert btts["market_stats"]["measurable"] == 1 and btts["market_stats"]["hits"] == 0
    assert btts["rows"][0]["result_hit"] is False
    totals = client.get("/api/history?market=totals&outcome=over2.5&settled=true").json()
    assert totals["market_stats"]["hits"] == 1 and totals["rows"][0]["result_hit"] is True
    assert client.get("/api/history?market=1x2&outcome=D&settled=true").json()["rows"] == []
    btts_page = client.get("/history?market=btts&outcome=no")
    assert "0/1 hits" in btts_page.text and "✗ Miss" in btts_page.text
    # Phase 2: tabs, always-visible market chips, pagination + pending mode.
    assert "settled_mode=pending" in page.text and "Hit rates on settled games" in page.text
    assert "Totals O/U 2.5 1/1 (100.0%)" in page.text
    pending = client.get("/api/history?settled_mode=pending").json()
    assert pending["rows"] == [] and pending["filtered_total"] == 0
    paged = client.get("/api/history?limit=1&offset=1").json()
    assert paged["rows"] == [] and paged["filtered_total"] == 1 and paged["offset"] == 1
    # Dashboard upcoming-fixtures filter by predicted outcome.
    assert "Arsenal" in client.get("/?market=1x2&outcome=H").text
    assert "Arsenal" not in client.get("/?market=1x2&outcome=A").text
    # Backtest archive source (built from a minimal predictions.csv in clean-data).
    from football_predictions.prediction_log import build_backtest_history

    clean = tmp_path / "clean-data"
    (clean / "predictions.csv").write_text(
        "date,league,leagueName,homeTeam,awayTeam,time,pH,pD,pA,fullTimeHomeGoals,fullTimeAwayGoals,fullTimeResult,pred_1x2,p_btts,exp_total_goals\n"
        "2021-01-01,E0,Premier League,OldHome,OldAway,15:00,0.6,0.25,0.15,2,1,H,H,0.55,3.1\n",
        encoding="utf-8")
    assert build_backtest_history(clean) == 1
    back = client.get("/api/history?source=backtest").json()
    assert back["total"] == 1 and back["rows"][0]["home"] == "OldHome" and back["rows"][0]["source"] == "backtest"
    live = client.get("/api/history?source=live").json()
    assert live["total"] == 1 and live["rows"][0]["home"] == "Arsenal"


def test_settle_job_trigger(tmp_path):
    _seed(tmp_path)
    ran = []

    def settle_runner(log_path):
        ran.append(log_path)
        return 0

    runners = {"fetch_predict": lambda log: 0, "train": lambda log: 0,
               "overnight": lambda log: 0, "settle": settle_runner}
    c = TestClient(create_app(root=tmp_path, runners=runners))
    assert c.post("/api/jobs/settle").status_code == 202
    job = _wait_done(c)
    assert job["status"] == "done" and job["name"] == "settle" and ran


def test_dashboard_shows_ft_score_for_settled_fixture(tmp_path):
    _seed(tmp_path)
    future1 = (date.today() + timedelta(days=3)).isoformat()
    ledger_path = tmp_path / "prediction_log.csv"
    ledger = pd.read_csv(ledger_path)
    extra = ledger.iloc[[0]].copy()
    extra["date"] = future1
    pd.concat([ledger, extra], ignore_index=True).to_csv(ledger_path, index=False)
    runners = {"fetch_predict": lambda log: 0, "train": lambda log: 0,
               "overnight": lambda log: 0, "settle": lambda log: 0}
    c = TestClient(create_app(root=tmp_path, runners=runners))
    page = c.get("/")
    assert page.status_code == 200 and "(FT 2-1)" in page.text and 'class="finished"' in page.text
    assert "datehead" in page.text  # per-date separator rows on the dashboard


def test_multibets_page_and_api(client):
    data = client.get("/api/multibets?profile=balanced&legs=2&hybrid=false").json()
    assert data["suggestions"], "expected at least one 2-leg combination from seeded fixtures"
    top = data["suggestions"][0]
    assert top["n_legs"] == 2
    assert top["combined_prob"] == pytest.approx(0.58 * 0.58, rel=1e-3)  # Arsenal 1X2 x Man City BTTS Yes
    fixtures = {(leg["home"], leg["away"]) for leg in top["legs"]}
    assert len(fixtures) == 2
    page = client.get("/multibets?profile=balanced&legs=2&hybrid=false")
    assert page.status_code == 200 and "Multibet suggestions" in page.text and "Arsenal" in page.text
    assert 'type="number"' in page.text and 'max="10"' in page.text  # user-chosen leg count
    # Date-range filtering: seeded fixtures are today+3 (Arsenal) and today+4 (Man City).
    future1 = (date.today() + timedelta(days=3)).isoformat()
    future2 = (date.today() + timedelta(days=4)).isoformat()
    ranged = client.get(f"/api/multibets?profile=balanced&legs=2&hybrid=false&from_date={future1}&to_date={future1}").json()
    assert ranged["from_date"] == future1 and ranged["to_date"] == future1
    assert ranged["candidates"] == 2 and ranged["suggestions"] == []  # one fixture only -> no distinct pair
    ranged_page = client.get(f"/multibets?from_date={future2}&to_date={future2}")
    assert f'value="{future2}"' in ranged_page.text


def test_to_sast_time_conversion():
    from football_predictions.web import _source_tz_name, to_sast_time

    assert to_sast_time("2026-12-12", "15:00", "Europe/London") == "17:00"  # GMT winter: +2
    assert to_sast_time("2026-07-01", "15:00", "Europe/London") == "16:00"  # BST summer: +1
    assert to_sast_time("2026-07-01", "15:00", "UTC") == "17:00"
    assert to_sast_time("2026-12-12", "15:00", "Europe/Madrid") == "16:00"  # CET winter: +1
    assert to_sast_time("2026-12-12", "", "UTC") == ""
    assert _source_tz_name("E0", "model") == "Europe/London"   # Guardian
    assert _source_tz_name("N1", "model") == "UTC"              # FootyStats
    assert _source_tz_name("N1", "backtest") == "Europe/Amsterdam"  # football-data local
    assert _source_tz_name("UEL", "hybrid") == "Europe/London"


def test_dashboard_shows_sast_times(client):
    from football_predictions.web import to_sast_time

    future1 = (date.today() + timedelta(days=3)).isoformat()
    expected = to_sast_time(future1, "16:30", "Europe/London")  # seeded Arsenal row (E0, Guardian)
    page = client.get("/")
    assert page.status_code == 200
    assert expected in page.text and "South Africa Time" in page.text
    assert "(SAST)" in page.text  # hybrid kickoff header


def test_health(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_dashboard_renders_fixtures(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Arsenal" in r.text and "Fetch + predict" in r.text and "E0" in r.text
    assert 'id="job-poll"' in r.text and "data-job-status" in r.text  # live job polling enabled locally
    assert "No modeled-league fixtures today" in r.text  # seeded fixtures are all future-dated
    assert "PastTeam" not in r.text and "7 days from today" in r.text  # stale past rows hidden
    assert "Today's other games" in r.text and "TodayTeam" in r.text and "Europa League" in r.text
    assert "StaleTeam" not in r.text  # yesterday's unmodeled rows are stale, too


def test_dashboard_today_section_lists_todays_modeled_games(tmp_path):
    """SAST-today modeled fixtures get a top section (not buried in league cards)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    _seed(tmp_path)
    fx_path = tmp_path / "clean-data" / "fixture_predictions.csv"
    fx = pd.read_csv(fx_path)
    today_row = fx.loc[1].copy()  # the future Arsenal row as a template
    today_row["date"] = datetime.now(ZoneInfo("Africa/Johannesburg")).date().isoformat()
    today_row["home"] = "TodayModeled"
    today_row["away"] = "TodayOpp"
    fx = pd.concat([fx, pd.DataFrame([today_row])], ignore_index=True)
    fx.to_csv(fx_path, index=False)
    runners = {"fetch_predict": lambda log: 0, "train": lambda log: 0, "overnight": lambda log: 0}
    c = TestClient(create_app(root=tmp_path, runners=runners))
    page = c.get("/")
    assert page.status_code == 200
    assert "Today's games" in page.text and "TodayModeled" in page.text
    assert "No modeled-league fixtures today" not in page.text
    # The today section appears before the by-league fixture cards.
    assert page.text.index("TodayModeled") < page.text.index("Premier League (E0")


def test_dashboard_past_summary_always_visible(client):
    """Past-prediction stats sit on the dashboard itself — no button/form needed."""
    r = client.get("/")
    assert r.status_code == 200
    assert "Past predictions — summary" in r.text
    # Seeded ledger: 1 modeled prediction, settled, predicted H and result H.
    assert "1 settled" in r.text and "100.0%" in r.text and "Modeled leagues" in r.text


def test_dashboard_tolerates_unpriced_rows(tmp_path):
    """All-NaN edge columns (odds fetch failed for a league) must not crash the dashboard."""
    _seed(tmp_path)
    fx_path = tmp_path / "clean-data" / "fixture_predictions.csv"
    fx = pd.read_csv(fx_path)
    for col in ("edge_best_h", "edge_best_d", "edge_best_a", "odds_median_h"):
        fx.loc[1, col] = float("nan")  # row 1 = first future-dated row (row 0 is in the past, filtered out)
    fx.to_csv(fx_path, index=False)
    runners = {"fetch_predict": lambda log: 0, "train": lambda log: 0, "overnight": lambda log: 0}
    c = TestClient(create_app(root=tmp_path, runners=runners))
    assert c.get("/").status_code == 200
    data = c.get("/api/fixtures").json()
    assert data["count"] == 2
    assert data["leagues"]["E0"][0]["_edge_best_max"] is None


def test_api_fixtures_and_metrics(client):
    fx = client.get("/api/fixtures").json()
    assert fx["count"] == 2 and len(fx["leagues"]["E0"]) == 2
    assert fx["unmodeled_today_count"] == 1
    assert fx["unmodeled_today"]["Europa League"][0]["home"] == "TodayTeam"
    m = client.get("/api/metrics").json()
    assert m["pooled"] and m["baseline"] and m["ece"]
    page = client.get("/metrics")
    assert page.status_code == 200 and "1.0043" in page.text
    assert "Live prediction log" in page.text and "1.0000" in page.text  # seeded settled ledger row: correct H pick
    assert "<svg" in page.text and "Backtest vs Live" in page.text and "Calibration" in page.text


def test_calibration_svg_helper():
    import pandas as pd

    from football_predictions.web import _calibration_svg

    bins = pd.DataFrame([
        {"market": "1X2", "model": "gbm", "class_label": "H", "mean_pred": 0.3, "obs_freq": 0.28},
        {"market": "1X2", "model": "gbm", "class_label": "H", "mean_pred": 0.6, "obs_freq": 0.63},
        {"market": "1X2", "model": "gbm", "class_label": "D", "mean_pred": 0.25, "obs_freq": 0.24},
    ])
    svg = _calibration_svg(bins)
    assert "<svg" in svg and "<polyline" in svg and "Predicted probability" in svg
    assert _calibration_svg(pd.DataFrame()) == ""


def test_tier_c_rows_not_empty_looking(client, tmp_path):
    # Dashboard: Tier C games render as a compact no-prediction list, not dash rows.
    today_csv = tmp_path / "soccer-data" / "today_unmodeled.csv"
    df = pd.read_csv(today_csv)
    extra = {c: None for c in df.columns}
    extra.update({"date": date.today().isoformat(), "competition": "League Two",
                  "home": "NoPredHome", "away": "NoPredAway", "time": "15:00", "tier": "C"})
    pd.concat([df, pd.DataFrame([extra])], ignore_index=True).to_csv(today_csv, index=False)
    dash = client.get("/")
    assert "NoPredHome" not in dash.text  # Tier C (no prediction) games are not shown
    # History: a settled Tier C row shows words, not bare dashes.
    ledger_path = tmp_path / "prediction_log.csv"
    ledger = pd.read_csv(ledger_path)
    row = {c: None for c in ledger.columns}
    row.update({"date": date.today().isoformat(), "time": "15:00", "league": "League Two",
                "competition": "League Two", "home": "NoPredHome", "away": "NoPredAway",
                "source": "hybrid", "tier": "C", "actual_home_goals": 1, "actual_away_goals": 0,
                "actual_outcome": "H"})
    pd.concat([ledger, pd.DataFrame([row])], ignore_index=True).to_csv(ledger_path, index=False)
    hist_default = client.get("/history?league=League%20Two")
    assert "NoPredHome" not in hist_default.text  # no-prediction rows hidden by default
    hist = client.get("/history?league=League%20Two&show_nopred=1")
    assert hist.status_code == 200 and "NoPredHome" in hist.text and "No prediction" in hist.text and "1-0" in hist.text


def _wait_done(client, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get("/api/jobs").json()["current"]
        if job.get("status") in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_job_trigger_runs_and_logs(client):
    r = client.post("/api/jobs/fetch-predict")
    assert r.status_code == 202
    job_id = r.json()["id"]
    job = _wait_done(client)
    assert job["status"] == "done" and job["id"] == job_id
    log = client.get(f"/api/jobs/{job_id}/log").json()
    assert any("started" in line for line in log["lines"])
    assert client.get("/api/jobs/nope/log").status_code == 404


def test_job_busy_conflict(tmp_path):
    _seed(tmp_path)
    release = threading.Event()

    def slow(log_path):
        release.wait(timeout=10)
        return 0

    app = create_app(root=tmp_path, runners={"fetch_predict": slow, "train": slow, "overnight": slow})
    c = TestClient(app)
    assert c.post("/api/jobs/train").status_code == 202
    assert c.post("/api/jobs/fetch-predict").status_code == 409
    release.set()
    job = _wait_done(c)
    assert job["status"] == "done" and job["name"] == "train"


def test_form_trigger_redirects(client):
    r = client.post("/jobs/fetch-predict", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert _wait_done(client)["status"] == "done"
