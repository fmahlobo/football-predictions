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
    pd.DataFrame([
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


def test_health(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_dashboard_renders_fixtures(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Arsenal" in r.text and "Fetch + predict" in r.text and "E0" in r.text
    assert "No modeled-league fixtures today" in r.text  # seeded fixtures are all future-dated


def test_api_fixtures_and_metrics(client):
    fx = client.get("/api/fixtures").json()
    assert fx["count"] == 2 and len(fx["leagues"]["E0"]) == 2
    m = client.get("/api/metrics").json()
    assert m["pooled"] and m["baseline"] and m["ece"]
    page = client.get("/metrics")
    assert page.status_code == 200 and "1.0043" in page.text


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
