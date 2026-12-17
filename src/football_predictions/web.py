"""Local web dashboard + job triggers (FastAPI, localhost only by default).

API-first: JSON endpoints under /api/* are the contract; the HTML pages are
server-rendered from the same service functions. Job triggers run through a
single-flight JobManager sharing logs/.automation.lock with the overnight
script (fcntl.flock is compatible with flock(1) used there).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import subprocess
import threading
import time
import traceback
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .config import DEFAULT_LEAGUES, LEAGUES
from .multibets import build_multibets
from .prediction_log import evaluate_ledger, read_ledger

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def predict_fixtures_file(*args, **kwargs):
    """Lazy delegate to pipeline.predict_fixtures_file.

    The pipeline pulls in sklearn/scipy; importing it lazily keeps the
    read-only dashboard (e.g. the Vercel deployment) importable without the
    heavy training stack. Tests may monkeypatch this name on the module.
    """
    from .pipeline import predict_fixtures_file as _predict

    return _predict(*args, **kwargs)


def train_and_save_models(*args, **kwargs):
    """Lazy delegate to pipeline.train_and_save_models (see predict_fixtures_file)."""
    from .pipeline import train_and_save_models as _train

    return _train(*args, **kwargs)


# ---- Vercel Web Analytics: visitor counter (server-side, cached) -----------

_VISITOR_CACHE: dict = {"at": 0.0, "data": None, "set": False}
_VISITOR_TTL_SECONDS = 300


def _env_file_value(path: Path, key: str) -> str:
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def _fetch_vercel_json(url: str, headers: dict) -> dict:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def visitor_stats(root: Path, transport=None, days: int = 30) -> dict | None:
    """Total visitors/pageviews (last `days`) from the Vercel Web Analytics Query API.

    Token resolution: VERCEL_TOKEN env -> <root>/.env. Project/team IDs:
    env (VERCEL_PROJECT_ID is set by Vercel itself; VERCEL_TEAM_ID set via
    `vercel env add`) -> <root>/.vercel/project.json (local CLI link).
    Returns None when not configured or the API call fails. Cached 5 min.
    """
    now_mono = time.monotonic()
    if _VISITOR_CACHE["set"] and now_mono - _VISITOR_CACHE["at"] < _VISITOR_TTL_SECONDS:
        return _VISITOR_CACHE["data"]
    result = None
    try:
        token = (os.environ.get("VERCEL_TOKEN") or os.environ.get("VERCEL_ACCESS_TOKEN")
                 or _env_file_value(Path(root) / ".env", "VERCEL_TOKEN"))
        project_id = os.environ.get("VERCEL_PROJECT_ID", "")
        team_id = os.environ.get("VERCEL_TEAM_ID", "")
        if not project_id or not team_id:
            try:
                linked = json.loads((Path(root) / ".vercel" / "project.json").read_text(encoding="utf-8"))
                project_id = project_id or str(linked.get("projectId", ""))
                team_id = team_id or str(linked.get("orgId", ""))
            except (OSError, ValueError):
                pass
        if token and project_id:
            today = date.today()
            params = {"projectId": project_id,
                      "since": (today - timedelta(days=days)).isoformat(),
                      "until": today.isoformat()}
            if team_id:
                params["teamId"] = team_id
            url = ("https://api.vercel.com/v1/query/web-analytics/visits/count?"
                   + urllib.parse.urlencode(params))
            payload = (transport or _fetch_vercel_json)(
                url, {"Authorization": f"Bearer {token}", "Accept": "application/json"})
            data = payload.get("data") or {}
            result = {"visitors": int(data.get("visitors", 0)),
                      "pageviews": int(data.get("pageviews", 0)), "days": days}
    except Exception:
        result = None
    _VISITOR_CACHE.update({"at": now_mono, "data": result, "set": True})
    return result


class JobBusyError(RuntimeError):
    pass


@dataclass
class Job:
    id: str
    name: str
    status: str = "running"  # running | done | failed
    started_at: str = ""
    finished_at: str = ""
    log_path: str = ""
    message: str = ""

    def as_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "status": self.status,
                "started_at": self.started_at, "finished_at": self.finished_at,
                "log_path": self.log_path, "message": self.message}


class JobManager:
    """Single-flight job runner. In-process jobs take the shared automation
    lock; the overnight job delegates locking to overnight_run.sh itself."""

    def __init__(self, lock_path: Path, runners: dict):
        self.lock_path = Path(lock_path)
        self.runners = runners
        self.current: Job | None = None
        self.history: list[Job] = []
        self._state_lock = threading.Lock()

    def start(self, name: str) -> Job:
        if name not in self.runners:
            raise KeyError(name)
        with self._state_lock:
            if self.current is not None and self.current.status == "running":
                raise JobBusyError(f"job {self.current.name} already running")
            now = datetime.now()
            log_path = self.lock_path.parent / f"webjob-{now:%Y%m%d-%H%M%S}-{name}.log"
            job = Job(id=f"{now:%Y%m%dT%H%M%S}-{name}", name=name,
                      started_at=now.isoformat(timespec="seconds"), log_path=str(log_path))
            self.current = job
            self.history.append(job)
            self.history = self.history[-20:]
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job: Job) -> None:
        log_path = Path(job.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = None
        try:
            if job.name != "overnight":
                lock_fh = open(self.lock_path, "a+")
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    job.status = "failed"
                    job.message = "automation lock held (scheduled run in progress?)"
                    return
            with open(log_path, "a", encoding="utf-8") as fh, \
                    contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
                print(f"job {job.name} started {job.started_at}", flush=True)
                try:
                    rc = self.runners[job.name](log_path)
                except Exception:
                    traceback.print_exc()
                    rc = 1
                print(f"job {job.name} finished rc={rc}", flush=True)
            job.status = "done" if rc in (0, None) else "failed"
            if rc not in (0, None):
                job.message = f"exit code {rc} (see log)"
        finally:
            job.finished_at = datetime.now().isoformat(timespec="seconds")
            if lock_fh is not None:
                lock_fh.close()

    def status(self) -> dict:
        job = self.current
        return job.as_dict() if job else {"status": "idle"}

    def log_tail(self, job_id: str | None = None, n: int = 120) -> list[str]:
        job = None
        for cand in [self.current, *reversed(self.history)]:
            if cand is not None and (job_id is None or cand.id == job_id):
                job = cand
                break
        if job is None:
            raise KeyError(job_id)
        p = Path(job.log_path)
        if not p.exists():
            return []
        return p.read_text(encoding="utf-8", errors="ignore").splitlines()[-n:]


FETCH_PREDICT_DAYS = 7


def _fetch_window(press_day: date, days: int = FETCH_PREDICT_DAYS) -> tuple[date, date]:
    """Inclusive fetch window anchored to the press day: day 1 is press day itself."""
    return press_day, press_day + timedelta(days=days - 1)


def _run_fetch_predict(data_root: Path, models_dir: Path, clean_dir: Path,
                       press_day: date, days: int = FETCH_PREDICT_DAYS) -> int:
    """Fetch modeled-league fixtures for [press_day, press_day+days) and predict them.

    The window is evaluated when the job runs (i.e. when the user presses the
    button), never at server start, so pressing fetch+predict on any day
    always covers that day onward.
    """
    from .footystats_fixtures import fetch_fixtures as fs_fetch
    from .guardian_fixtures import (
        fetch_fixtures as g_fetch,
        filter_today_unmodeled,
        write_fixtures_csv,
        write_today_unmodeled_csv,
    )
    from .odds_api import OddsClient

    start, end = _fetch_window(press_day, days)
    print(f"fetch window: {start} to {end} ({days} days, day 1 = press day {press_day})", flush=True)
    gf, gstats = g_fetch(days=days, start=start)
    ff, _ = fs_fetch(days=days, start=start)
    frames = [f for f in (gf, ff) if len(f)]
    target = data_root / "fixtures.csv"
    # Today's games in competitions without a model: listed on the dashboard,
    # never predicted. Written even when there are no modeled fixtures.
    skipped = gstats.get("skipped_fixtures") if isinstance(gstats, dict) else None
    unmodeled_path = write_today_unmodeled_csv(skipped, press_day, data_root / "today_unmodeled.csv")
    n_unmodeled = len(filter_today_unmodeled(skipped, press_day))
    print(f"today's unmodeled games: {n_unmodeled} -> {unmodeled_path} (listed; hybrid predictions below)", flush=True)

    def _hybrid_today() -> None:
        """Hybrid (experimental) probabilities for today's unmodeled games + ledger rows."""
        today_df = filter_today_unmodeled(skipped, press_day)
        if not len(today_df):
            return
        try:
            from .hybrid import enrich_today_unmodeled

            ledger_p = Path(data_root).parent / "prediction_log.csv"
            enriched, appended, skipped_log = enrich_today_unmodeled(
                today_df, data_root, unmodeled_path, odds_client=OddsClient(), ledger_path=ledger_p)
            tier_counts = enriched["tier"].value_counts().to_dict() if "tier" in enriched.columns else {}
            print(f"hybrid predictions for {press_day}: {len(enriched)} games "
                  f"(Tier A {tier_counts.get('A', 0)}, B {tier_counts.get('B', 0)}, C {tier_counts.get('C', 0)}) "
                  f"-> {unmodeled_path}", flush=True)
            print(f"prediction log: +{appended} hybrid row(s), {skipped_log} skipped "
                  f"(duplicate/late) -> {ledger_p}", flush=True)
        except Exception:
            traceback.print_exc()
            print("  ! hybrid predictions failed — today's games remain listed without probabilities", flush=True)

    if not frames:
        print(f"no modeled-league fixtures from {start} to {end}; nothing to predict", flush=True)
        write_fixtures_csv(pd.DataFrame(columns=["date", "league", "home", "away", "time"]), target)
        _hybrid_today()
        return 0
    fixtures = pd.concat(frames, ignore_index=True)
    # Defensive inclusive filter: never drop press-day games, never keep earlier ones.
    fixtures = fixtures[pd.to_datetime(fixtures["date"]) >= pd.Timestamp(start)]
    fixtures = fixtures.drop_duplicates(subset=["date", "league", "home", "away"], keep="first")
    fixtures = fixtures.sort_values(["date", "league", "time"], kind="stable").reset_index(drop=True)
    write_fixtures_csv(fixtures, target)
    if len(fixtures):
        dates = pd.to_datetime(fixtures["date"]).dt.date
        print(f"fetched {len(fixtures)} fixtures; {int((dates == press_day).sum())} on press day "
              f"{press_day}, earliest {dates.min()}, latest {dates.max()}", flush=True)
    else:
        print(f"no modeled-league fixtures from {start} to {end}; nothing to predict", flush=True)
        _hybrid_today()
        return 0
    odds = bool(OddsClient().api_key)
    predict_fixtures_file(target, data_root, models_dir, clean_dir, odds_source=odds)
    _hybrid_today()
    return 0


def _run_settle(root: Path, data_root: Path, clean_dir: Path) -> int:
    """Settle logged predictions with actual results and refresh the evaluation summary."""
    from .download import refresh_current_season
    from .prediction_log import backfill_results, evaluate_ledger

    ledger = Path(root) / "prediction_log.csv"
    print(f"refreshing current-season files for {len(DEFAULT_LEAGUES)} leagues...", flush=True)
    refresh_current_season(DEFAULT_LEAGUES, Path(data_root))
    settled = backfill_results(ledger, Path(data_root))
    print(f"backfilled {settled} new result(s) -> {ledger}", flush=True)
    summary = evaluate_ledger(ledger)
    out_path = Path(clean_dir) / "prediction_evaluation.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(f"evaluation -> {out_path}", flush=True)
    for r in summary.itertuples():
        if r.scope == "ALL" and r.league == "ALL" and r.tier == "ALL":
            def fmt(v):
                return f"{v:.4f}" if pd.notna(v) else "—"
            print(f"  ALL: predicted={r.n_predictions} settled={r.n_settled} accuracy={fmt(r.accuracy)} "
                  f"logloss={fmt(r.logloss)} rps={fmt(r.rps)}", flush=True)
    return 0


def _default_runners(root: Path, clean_dir: Path, data_root: Path, models_dir: Path) -> dict:
    def fetch_predict(log_path: Path) -> int:
        return _run_fetch_predict(data_root, models_dir, clean_dir, date.today())

    def train(log_path: Path) -> int:
        train_and_save_models(DEFAULT_LEAGUES, data_root, models_dir)
        return 0

    def settle(log_path: Path) -> int:
        return _run_settle(root, data_root, clean_dir)

    def overnight(log_path: Path) -> int:
        with open(log_path, "ab") as lf:
            return subprocess.run(["bash", str(root / "scripts" / "overnight_run.sh")],
                                  cwd=root, stdout=lf, stderr=subprocess.STDOUT).returncode

    return {"fetch_predict": fetch_predict, "train": train, "overnight": overnight, "settle": settle}


_GUARDIAN_CODES = {"E0", "E1", "E2", "D1", "I1", "SP1", "F1"}
_FOOTYSTATS_CODES = {"N1", "P1", "B1"}
_BACKTEST_TZ = {"E0": "Europe/London", "E1": "Europe/London", "E2": "Europe/London",
                "SP1": "Europe/Madrid", "D1": "Europe/Berlin", "I1": "Europe/Rome",
                "F1": "Europe/Paris", "N1": "Europe/Amsterdam", "B1": "Europe/Brussels",
                "P1": "Europe/Lisbon"}


def _source_tz_name(league: str | None, source: str | None) -> str:
    """Timezone the stored kickoff time was recorded in, by league + source."""
    code = str(league or "").strip().upper()
    if (source or "").strip().lower() == "backtest":
        return _BACKTEST_TZ.get(code, "UTC")  # football-data files: league-local time
    if code in _FOOTYSTATS_CODES:
        return "UTC"  # FootyStats pages list UTC
    return "Europe/London"  # Guardian pages (modeled + hybrid competitions) list UK time


def to_sast_time(date_str, time_str, tz_name: str) -> str:
    """Convert a stored kickoff time to South Africa Time (UTC+2) shown as HH:MM.

    Conversion happens server-side (background for the user); date-aware via
    zoneinfo so UK summer (BST) vs winter (GMT) offsets are handled.
    Returns "" for missing times, original HH:MM if unparseable.
    """
    raw = str(time_str or "").strip()
    if len(raw) < 5:
        return ""
    try:
        from zoneinfo import ZoneInfo

        d = pd.to_datetime(str(date_str)[:10]).date()
        dt = datetime.combine(d, dt_time(int(raw[:2]) % 24, int(raw[3:5]) % 60),
                              tzinfo=ZoneInfo(tz_name)).astimezone(ZoneInfo("Africa/Johannesburg"))
        return dt.strftime("%H:%M")
    except Exception:
        return raw[:5]


def _resolve_market(market: str | None, outcome: str | None) -> tuple[str, str, float | None]:
    """Normalise (market, outcome) filter params; infer market from a specific outcome.

    Markets: all | 1x2 | btts | totals. Outcomes: all | H/D/A (1x2) |
    yes/no (BTTS predicted) | over<line>/under<line> (expected total goals).
    Returns (market, outcome, totals_threshold_or_None).
    """
    market = (market or "all").strip().lower()
    outcome = (outcome or "all").strip().lower()
    if market == "all" and outcome not in ("", "all"):
        if outcome in ("h", "d", "a"):
            market = "1x2"
        elif outcome in ("yes", "no"):
            market = "btts"
        elif outcome.startswith(("over", "under")):
            market = "totals"
    thr = None
    if market == "totals":
        thr = 2.5
        if outcome.startswith(("over", "under")):
            try:
                thr = float(outcome[4:] if outcome.startswith("over") else outcome[5:])
            except ValueError:
                outcome = "all"
    if market not in ("all", "1x2", "btts", "totals"):
        market = "all"
    return market, outcome, thr


def _market_outcome_mask(df: pd.DataFrame, market: str, outcome: str, thr: float | None) -> pd.Series:
    """Rows whose *prediction* matches the requested market outcome."""
    all_true = pd.Series(True, index=df.index)
    if market == "1x2" and outcome in ("h", "d", "a"):
        if "pred_1x2" not in df.columns:
            return pd.Series(False, index=df.index)
        return df["pred_1x2"].astype(str).str.upper() == outcome.upper()
    if market == "btts" and outcome in ("yes", "no"):
        if "p_btts" not in df.columns:
            return pd.Series(False, index=df.index)
        p = pd.to_numeric(df["p_btts"], errors="coerce")
        return (p > 0.5) if outcome == "yes" else (p <= 0.5)
    if market == "totals" and outcome.startswith(("over", "under")) and thr is not None:
        if "exp_total_goals" not in df.columns:
            return pd.Series(False, index=df.index)
        exp = pd.to_numeric(df["exp_total_goals"], errors="coerce")
        return (exp > thr) if outcome.startswith("over") else (exp <= thr)
    return all_true


def _calibration_svg(bins: pd.DataFrame) -> str:
    """Server-rendered calibration curve (predicted vs observed) for 1X2 GBM bins."""
    if bins is None or not len(bins) or not {"market", "model", "class_label", "mean_pred", "obs_freq"} <= set(bins.columns):
        return ""
    sub = bins[(bins["market"] == "1X2") & (bins["model"] == "gbm")]
    if sub.empty:
        return ""
    colors = {"H": "#2f7d32", "D": "#757575", "A": "#1565c0"}
    W, H, L, T, B = 340, 320, 44, 14, 320 - 36
    R = W - 14

    def X(v):
        return L + (R - L) * float(v)

    def Y(v):
        return B - (B - T) * float(v)

    parts = [f'<svg viewBox="0 0 {W} {H}" width="340" height="320" role="img" aria-label="Calibration curve">']
    parts.append(f'<line x1="{X(0):.1f}" y1="{Y(0):.1f}" x2="{X(1):.1f}" y2="{Y(1):.1f}" stroke="#999" stroke-dasharray="4 3"/>')
    parts.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{B}" stroke="#333"/><line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="#333"/>')
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<text x="{X(tick):.1f}" y="{B + 14}" font-size="9" text-anchor="middle">{tick:g}</text>')
        parts.append(f'<text x="{L - 5}" y="{Y(tick) + 3:.1f}" font-size="9" text-anchor="end">{tick:g}</text>')
    lx = L + 6
    for label in ("H", "D", "A"):
        g = sub[sub["class_label"] == label].sort_values("mean_pred")
        if g.empty:
            continue
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(g["mean_pred"], g["obs_freq"]))
        parts.append(f'<polyline fill="none" stroke="{colors[label]}" stroke-width="2" points="{pts}"/>')
        for x, y in zip(g["mean_pred"], g["obs_freq"]):
            parts.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.5" fill="{colors[label]}"/>')
        parts.append(f'<text x="{lx}" y="{T + 12}" font-size="10" fill="{colors[label]}">{label} win</text>')
        lx += 58
    parts.append(f'<text x="{(L + R) / 2}" y="{H - 4}" font-size="10" text-anchor="middle">Predicted probability</text>')
    parts.append(f'<text x="12" y="{(T + B) / 2:.0f}" font-size="10" text-anchor="middle" '
                 f'transform="rotate(-90 12 {(T + B) / 2:.0f})">Observed frequency</text>')
    parts.append("</svg>")
    return "".join(parts)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return pd.DataFrame()


def _jsonable(value):
    if isinstance(value, float) and value != value:  # NaN (where() re-casts None back to NaN in float cols)
        return None
    if isinstance(value, float) and value in (float("inf"), float("-inf")):
        return None
    if isinstance(value, pd.Timestamp):
        return str(value)
    return value


def _records(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []
    return [{k: _jsonable(v) for k, v in row.items()} for row in df.to_dict("records")]


def create_app(root: Path | None = None, clean_dir: Path | None = None, data_root: Path | None = None,
               models_dir: Path | None = None, runners: dict | None = None,
               jobs_enabled: bool = True, analytics_enabled: bool | None = None) -> FastAPI:
    # jobs_enabled=False: read-only deployment (e.g. Vercel snapshot) — job
    # trigger endpoints refuse with 405 and the template hides the buttons.
    # analytics_enabled=None auto-detects the Vercel runtime (VERCEL=1 env).
    analytics_on = (os.environ.get("VERCEL") == "1") if analytics_enabled is None else analytics_enabled
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    clean_dir = Path(clean_dir) if clean_dir else root / "clean-data"
    data_root = Path(data_root) if data_root else root / "soccer-data"
    models_dir = Path(models_dir) if models_dir else root / "models"
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    manager = JobManager(root / "logs" / ".automation.lock",
                         runners=runners or _default_runners(root, clean_dir, data_root, models_dir))
    app = FastAPI(title="Football Predictions", docs_url=None, redoc_url=None)
    app.state.manager = manager
    app.state.root = root
    app.state.clean_dir = clean_dir
    app.state.data_root = data_root
    app.state.models_dir = models_dir
    app.state.ledger_path = root / "prediction_log.csv"
    _chip_cache: dict = {}

    # ---- service helpers -------------------------------------------------
    def _ledger_actuals() -> dict[tuple[str, str, str], tuple[str, str]]:
        """(date, home, away) -> (score, outcome) for settled ledger rows (FT markers)."""
        df = read_ledger(root / "prediction_log.csv")
        out: dict[tuple[str, str, str], tuple[str, str]] = {}
        if df.empty:
            return out
        settled = df[df["actual_outcome"].isin(["H", "D", "A"])]
        for r in settled.itertuples():
            if pd.notna(r.actual_home_goals) and pd.notna(r.actual_away_goals):
                key = (str(r.date)[:10], str(r.home), str(r.away))
                out[key] = (f"{int(r.actual_home_goals)}-{int(r.actual_away_goals)}", str(r.actual_outcome))
        return out

    def _today_sast() -> str:
        """Today's date in SAST. The deployed server runs in UTC, so plain
        date.today() rolls over two hours before SAST midnight and would
        hide today's (SAST) games in the 00:00-02:00 SAST window."""
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Africa/Johannesburg")).date().isoformat()

    def fixtures_payload(market: str = "all", outcome: str = "all") -> dict:
        df = _read_csv(clean_dir / "fixture_predictions.csv")
        if df.empty:
            return {}
        df = df.copy()
        _mkt, _out, _thr = _resolve_market(market, outcome)
        if _mkt != "all":
            df = df[_market_outcome_mask(df, _mkt, _out, _thr)]
            if df.empty:
                return {}
        if "date" in df.columns:
            # Dashboard is "from today onward": hide stale rows from an earlier
            # press instead of showing yesterday's games as if current.
            df = df[df["date"].astype(str).str.slice(0, 10) >= _today_sast()]
            if df.empty:
                return {}
        # Annotate finished games (settled in the ledger) with their FT score.
        _actuals = _ledger_actuals()
        _scores, _outs, _hits = [], [], []
        for d, h, a, pred in zip(df["date"].astype(str).str.slice(0, 10), df["home"].astype(str),
                                 df["away"].astype(str), df.get("pred_1x2", pd.Series([None] * len(df), index=df.index))):
            _s, _o = _actuals.get((d, h, a), ("", ""))
            _scores.append(_s); _outs.append(_o)
            _hits.append((str(pred) == _o) if _o else None)
        df["actual_score"] = _scores
        df["actual_outcome"] = _outs
        df["hit_1x2"] = pd.Series(_hits, index=df.index, dtype=object)
        df["time_sast"] = [to_sast_time(d, t, _source_tz_name(lg, "model"))
                           for d, t, lg in zip(df["date"].astype(str).str.slice(0, 10),
                                               df.get("time", pd.Series([None] * len(df), index=df.index)),
                                               df["league"].astype(str))]
        if "edge_best_h" in df.columns:
            eb = df[["edge_best_h", "edge_best_d", "edge_best_a"]].apply(
                pd.to_numeric, errors="coerce")
            df["_edge_best_max"] = eb.max(axis=1)  # NaN for unpriced rows (no crash)
            _sides = ["H", "D", "A"]
            df["_edge_best_side"] = [_sides[int(i)] for i in eb.to_numpy().argmax(axis=1)]
        grouped: dict[str, list[dict]] = {}
        for league, g in df.groupby("league"):
            grouped[str(league)] = _records(g)
        return grouped

    def unmodeled_today_payload() -> dict:
        """Today's fetched games in competitions without a model, grouped by competition.

        Listed only (no probabilities): the file is rewritten on each
        fetch+predict, and rows not dated today are hidden so a stale file
        from an earlier press never shows yesterday's games as today's.
        """
        df = _read_csv(data_root / "today_unmodeled.csv")
        if df.empty or "date" not in df.columns or "competition" not in df.columns:
            return {}
        df = df[df["date"].astype(str).str.slice(0, 10) == _today_sast()]
        if df.empty:
            return {}
        if "tier" in df.columns:
            # No-prediction games (Tier C: a team with no rating) are not shown.
            df = df[df["tier"].astype(str) != "C"]
            if df.empty:
                return {}
        _actuals = _ledger_actuals()
        _scores = []
        for r in df.itertuples():
            _d = str(getattr(r, "date", ""))[:10]
            _hc = str(getattr(r, "home_canonical", "") or r.home)
            _ac = str(getattr(r, "away_canonical", "") or r.away)
            _scores.append(_actuals.get((_d, _hc, _ac), _actuals.get((_d, str(r.home), str(r.away)), ("", "")))[0])
        df["actual_score"] = _scores
        df["time_sast"] = [to_sast_time(d, t, _source_tz_name(lg, "hybrid"))
                           for d, t, lg in zip(df["date"].astype(str).str.slice(0, 10),
                                               df.get("time", pd.Series([None] * len(df), index=df.index)),
                                               df.get("league", pd.Series([""] * len(df), index=df.index)).astype(str))]
        grouped: dict[str, list[dict]] = {}
        for comp, g in df.groupby("competition"):
            grouped[str(comp)] = _records(g)
        return grouped

    def past_summary_payload() -> dict:
        """Statistical summary of past (settled) predictions from the live
        ledger, for the always-visible dashboard card. Metrics are computed
        over settled rows only; pending kickoffs count as predicted/unsettled.
        """
        from .prediction_log import evaluate_ledger

        def _f(v):
            try:
                return float(v) if pd.notna(v) else None
            except (TypeError, ValueError):
                return None

        labels = {"modeled": "Modeled leagues", "A": "Hybrid A", "B": "Hybrid B",
                  "C": "Hybrid C (no prediction)"}
        order = {"modeled": 0, "A": 1, "B": 2, "C": 3}
        summary = evaluate_ledger(root / "prediction_log.csv")
        all_row = summary[(summary["scope"] == "ALL")].iloc[0] if len(summary) else {}
        tiers = []
        for r in summary[summary["scope"] == "tier"].itertuples():
            tiers.append({
                "tier": str(r.tier), "label": labels.get(str(r.tier), str(r.tier)),
                "n_predictions": int(r.n_predictions), "n_settled": int(r.n_settled),
                "accuracy": _f(r.accuracy), "logloss": _f(r.logloss_model),
                "rps": _f(r.rps), "btts_logloss": _f(r.btts_logloss),
            })
        tiers.sort(key=lambda t: (order.get(t["tier"], 99), t["tier"]))
        return {
            "n_predictions": int(all_row.get("n_predictions", 0)) if len(all_row) else 0,
            "n_settled": int(all_row.get("n_settled", 0)) if len(all_row) else 0,
            "accuracy": _f(all_row.get("accuracy")),
            "logloss": _f(all_row.get("logloss_model")),
            "rps": _f(all_row.get("rps")),
            "btts_logloss": _f(all_row.get("btts_logloss")),
            "tiers": tiers,
        }

    def model_chips() -> list[dict]:
        chips = []
        for path in sorted(models_dir.glob("*.joblib")):
            mtime = path.stat().st_mtime
            key = str(path)
            if key not in _chip_cache or _chip_cache[key][0] != mtime:
                trained, kind = "?", "?"
                try:
                    from .persist import load_league_model

                    saved = load_league_model(path)
                    trained = saved.trained_through
                    kind = getattr(saved.bundle.config, "kind", "?")
                except Exception:
                    pass
                _chip_cache[key] = (mtime, {"league": path.stem, "trained_through": trained, "kind": kind})
            chips.append(_chip_cache[key][1])
        return chips

    def timer_next() -> str:
        try:
            out = subprocess.run(["systemctl", "--user", "list-timers", "--all", "--no-pager"],
                                 capture_output=True, text=True, timeout=5).stdout
            for line in out.splitlines():
                if "football-predictions-weekly.timer" in line:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0][0].isdigit():
                        return f"{parts[0]} {parts[1]}"
        except Exception:
            pass
        return "unknown"

    def metrics_payload() -> dict:
        metrics = _read_csv(clean_dir / "metrics.csv")
        pooled = []
        if not metrics.empty and "league" in metrics.columns:
            pooled = _records(metrics[metrics["league"] == "ALL"])
        snap_path = clean_dir / "phase5" / "baseline_phase3_snapshot.csv"
        snap = _read_csv(snap_path)
        baseline = _records(snap[snap["league"] == "ALL"]) if not snap.empty and "league" in snap else []
        ece_rows = []
        bins = _read_csv(clean_dir / "reliability_bins.csv")
        if not bins.empty and "league" in bins.columns:
            all_bins = bins[bins["league"] == "ALL"]
            for keys, g in all_bins.groupby(["market", "model", "class_label"]):
                n = g["n"].sum()
                if n:
                    ece = float((g["n"] / n * (g["obs_freq"] - g["mean_pred"]).abs()).sum())
                    ece_rows.append({"market": keys[0], "model": keys[1], "class_label": keys[2],
                                     "ece": round(ece, 4), "width_pct": round(min(ece / 0.05 * 100, 100), 1)})
        try:
            ledger_summary = evaluate_ledger(root / "prediction_log.csv")
            ledger_rows = _records(ledger_summary)
        except Exception:
            ledger_summary = pd.DataFrame()
            ledger_rows = []
        # Backtest (walk-forward pooled GBM) vs live ledger headline comparison.
        def _pooled(metric):
            for r in pooled:
                if r.get("market") == "1X2" and r.get("model") == "gbm" and r.get("metric") == metric:
                    return r.get("value")
            return None

        live_all = {}
        if len(ledger_summary):
            sel = ledger_summary[(ledger_summary["scope"] == "ALL") & (ledger_summary["tier"] == "ALL")]
            if len(sel):
                live_all = sel.iloc[0].to_dict()
        comparison = {
            "backtest_logloss": _pooled("log_loss"), "backtest_accuracy": _pooled("accuracy"),
            "live_logloss": (float(live_all["logloss"]) if live_all and pd.notna(live_all.get("logloss")) else None),
            "live_logloss_model": (float(live_all["logloss_model"]) if live_all and pd.notna(live_all.get("logloss_model")) else None),
            "live_accuracy": (float(live_all["accuracy"]) if live_all and pd.notna(live_all.get("accuracy")) else None),
            "live_settled": int(live_all.get("n_settled", 0)) if live_all else 0,
        }
        return {"pooled": pooled, "baseline": baseline, "ece": ece_rows, "ledger": ledger_rows,
                "calibration_svg": _calibration_svg(bins), "comparison": comparison}

    def history_payload(league_filter: str = "", settled_only: bool = False, limit: int = 100,
                        market: str = "all", outcome: str = "all", source: str = "live",
                        settled_mode: str | None = None, offset: int = 0,
                        hide_nopred: bool = False) -> dict:
        """Past predictions vs actual results (latest first).

        Sources: 'live' = prediction_log.csv (pre-kickoff records),
        'backtest' = walk-forward archive (clean_dir/backtest_history.csv,
        built by scripts/build_backtest_history.py), 'all' = both merged.
        Market/outcome filters select by *predicted* outcome per bet type
        (1X2 pick, BTTS yes/no, expected-total over/under a line); the
        returned market_stats summarise hit rate for the selected market.
        """
        market, outcome, thr = _resolve_market(market, outcome)
        source = (source or "live").strip().lower()
        if source not in ("live", "backtest", "all"):
            source = "live"
        frames = []
        if source in ("live", "all"):
            frames.append(read_ledger(root / "prediction_log.csv"))
        archive_path = clean_dir / "backtest_history.csv"
        archive_available = archive_path.exists()
        if source in ("backtest", "all") and archive_available:
            frames.append(read_ledger(archive_path))
        df = pd.concat(frames, ignore_index=True) if frames else read_ledger(root / "prediction_log.csv")
        if df.empty:
            return {"rows": [], "total": 0, "settled": 0, "filtered_total": 0, "offset": 0,
                    "settled_mode": settled_mode or ("settled" if settled_only else "all"),
                    "competitions": [],
                    "market": market, "outcome": outcome, "source": source,
                    "archive_available": archive_available,
                    "market_chips": {m: {"measurable": 0, "hits": 0, "hit_rate": None}
                                     for m in ("1x2", "btts", "totals")},
                    "market_stats": {"market": market, "measurable": 0, "hits": 0, "hit_rate": None}}
        settled_mask = df["actual_outcome"].isin(["H", "D", "A"])
        total, settled_n = len(df), int(settled_mask.sum())
        competitions = sorted({str(v) for v in df["competition"].dropna().unique() if str(v)})
        if league_filter:
            df = df[(df["league"].astype(str) == league_filter) | (df["competition"].astype(str) == league_filter)]
            settled_mask = df["actual_outcome"].isin(["H", "D", "A"])
        if hide_nopred and "pH" in df.columns:
            df = df[pd.to_numeric(df["pH"], errors="coerce").notna()]
        if settled_mode is None:
            settled_mode = "settled" if settled_only else "all"
        if settled_mode not in ("all", "settled", "pending"):
            settled_mode = "all"
        base_df = df.copy()  # league/source-filtered, pre settled-mode/market filters (for chips)
        if settled_mode == "settled":
            df = df[settled_mask]
        elif settled_mode == "pending":
            df = df[~settled_mask]
        settled_mask = df["actual_outcome"].isin(["H", "D", "A"])
        if market != "all":
            df = df[_market_outcome_mask(df, market, outcome, thr)]
            settled_mask = df["actual_outcome"].isin(["H", "D", "A"])
        df = df.sort_values(["date", "time", "competition", "home"],
                            ascending=[False, False, True, True], kind="stable")
        limit = max(1, min(int(limit or 100), 500))
        offset = max(0, int(offset or 0))
        filtered_total = len(df)
        rows = _records(df.iloc[offset:offset + limit])

        def _result_hit(r, mkt=None, thr_val=None) -> bool | None:
            if r.get("actual_outcome") not in ("H", "D", "A"):
                return None
            mkt = market if mkt is None else mkt
            thr_use = thr if thr_val is None else thr_val
            if mkt == "btts":
                return ((r["p_btts"] > 0.5) == r["btts_actual"]) if r.get("p_btts") is not None and r.get("btts_actual") is not None else None
            if mkt == "totals":
                if r.get("exp_total_goals") is None or r.get("actual_home_goals") is None:
                    return None
                return ((float(r["exp_total_goals"]) > thr_use) == ((int(r["actual_home_goals"]) + int(r["actual_away_goals"])) > thr_use))
            pred = r.get("pred_1x2")
            if pred is None or (isinstance(pred, float) and pd.isna(pred)) or str(pred).strip() == "":
                return None
            return pred == r["actual_outcome"]

        for r in rows:
            is_settled = r.get("actual_outcome") in ("H", "D", "A")
            if is_settled and r.get("actual_home_goals") is not None and r.get("actual_away_goals") is not None:
                hg, ag = int(r["actual_home_goals"]), int(r["actual_away_goals"])
                r["actual_score"] = f"{hg}-{ag}"
                r["hit_1x2"] = (r.get("pred_1x2") == r["actual_outcome"]) if r.get("pred_1x2") else None
                r["btts_actual"] = (hg > 0 and ag > 0)
                r["top_hit"] = (r.get("top_score_1") == r["actual_score"]) if r.get("top_score_1") else None
            else:
                r["actual_score"], r["hit_1x2"], r["btts_actual"], r["top_hit"] = "", None, None, None
            r["result_hit"] = _result_hit(r)
            r["time_sast"] = to_sast_time(r.get("date", ""), r.get("time", ""),
                                          _source_tz_name(r.get("league", ""), r.get("source", "")))
        # Stats cover the whole filtered set, not just the displayed page.
        def _stats_over(frame: pd.DataFrame, mkt: str, thr_val) -> dict:
            hits = meas_total = 0
            settled_frame = frame[frame["actual_outcome"].isin(["H", "D", "A"])]
            for _, r in settled_frame.iterrows():
                rec = {k: r.get(k) for k in ("actual_outcome", "pred_1x2", "p_btts", "exp_total_goals",
                                             "actual_home_goals", "actual_away_goals")}
                if pd.notna(rec["actual_home_goals"]) and pd.notna(rec["actual_away_goals"]):
                    rec["btts_actual"] = int(rec["actual_home_goals"]) > 0 and int(rec["actual_away_goals"]) > 0
                else:
                    rec["btts_actual"] = None
                for kk in ("p_btts", "exp_total_goals"):
                    if rec.get(kk) is None or (isinstance(rec.get(kk), float) and pd.isna(rec[kk])):
                        rec[kk] = None
                hit = _result_hit(rec, mkt=mkt, thr_val=thr_val)
                if hit is not None:
                    meas_total += 1
                    hits += int(hit)
            return {"measurable": meas_total, "hits": hits,
                    "hit_rate": (hits / meas_total) if meas_total else None}

        _sel = _stats_over(df, market, thr)
        market_stats = {"market": market, "outcome": outcome, "threshold": thr, **_sel}
        market_chips = {"1x2": _stats_over(base_df, "1x2", None),
                        "btts": _stats_over(base_df, "btts", None),
                        "totals": _stats_over(base_df, "totals", 2.5)}
        return {"rows": rows, "total": total, "settled": settled_n, "filtered_total": filtered_total,
                "offset": offset, "settled_mode": settled_mode, "competitions": competitions,
                "market": market, "outcome": outcome, "source": source,
                "archive_available": archive_available, "market_stats": market_stats,
                "market_chips": market_chips}

    def upcoming_rows(include_hybrid: bool = True, from_date: str | None = None,
                      to_date: str | None = None) -> list[dict]:
        """Unfinished upcoming prediction rows (modeled + optionally hybrid) for multibets.

        Date window: from_date (default today) .. to_date (default unbounded),
        applied to fixture dates before leg generation.
        """
        actuals = _ledger_actuals()
        rows: list[dict] = []
        start = (from_date or _today_sast())[:10]
        end = (to_date or "")[:10] or None
        df = _read_csv(clean_dir / "fixture_predictions.csv")
        if not df.empty and "date" in df.columns:
            _dates = df["date"].astype(str).str.slice(0, 10)
            df = df[_dates >= start].copy()
            if end:
                df = df[df["date"].astype(str).str.slice(0, 10) <= end]
            df["competition"] = df["league"].map(lambda c: LEAGUES.get(str(c), str(c)))
            df["tier"] = "modeled"
            df["source"] = "model"
            df["actual_score"] = [actuals.get((str(d)[:10], str(h), str(a)), ("", ""))[0]
                                  for d, h, a in zip(df["date"].astype(str), df["home"].astype(str), df["away"].astype(str))]
            df["time_sast"] = [to_sast_time(d, t, _source_tz_name(lg, "model"))
                               for d, t, lg in zip(df["date"].astype(str).str.slice(0, 10),
                                                   df.get("time", pd.Series([None] * len(df), index=df.index)),
                                                   df["league"].astype(str))]
            rows.extend(_records(df))
        if include_hybrid:
            hdf = _read_csv(data_root / "today_unmodeled.csv")
            if not hdf.empty and "date" in hdf.columns:
                _hdates = hdf["date"].astype(str).str.slice(0, 10)
                hdf = hdf[_hdates >= start].copy()
                if end:
                    hdf = hdf[hdf["date"].astype(str).str.slice(0, 10) <= end]
                if "source" not in hdf.columns:
                    hdf["source"] = "hybrid"
                scores = []
                for r in hdf.itertuples():
                    _d = str(getattr(r, "date", ""))[:10]
                    _hc = str(getattr(r, "home_canonical", "") or r.home)
                    _ac = str(getattr(r, "away_canonical", "") or r.away)
                    scores.append(actuals.get((_d, _hc, _ac), actuals.get((_d, str(r.home), str(r.away)), ("", "")))[0])
                hdf["actual_score"] = scores
                hdf["time_sast"] = [to_sast_time(d, t, _source_tz_name(lg, "hybrid"))
                                    for d, t, lg in zip(hdf["date"].astype(str).str.slice(0, 10),
                                                        hdf.get("time", pd.Series([None] * len(hdf), index=hdf.index)),
                                                        hdf.get("league", pd.Series([""] * len(hdf), index=hdf.index)).astype(str))]
                rows.extend(_records(hdf))
        return rows

    # ---- pages -----------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request):
        try:
            tail = manager.log_tail(n=30)
        except KeyError:
            tail = []
        market_filter = request.query_params.get("market", "all")
        outcome_filter = request.query_params.get("outcome", "all")
        grouped = fixtures_payload(market_filter, outcome_filter)
        today_str = _today_sast()
        # Today's modeled games get their own section at the top: inside the
        # per-league cards they are just the first row, easy to miss.
        modeled_today = [r for rows in grouped.values() for r in rows
                         if str(r.get("date", ""))[:10] == today_str]
        modeled_today.sort(key=lambda r: (str(r.get("time_sast") or r.get("time") or ""),
                                          str(r.get("home", ""))))
        all_dates = [str(r["date"])[:10] for rows in grouped.values() for r in rows if r.get("date")]
        return templates.TemplateResponse(request, "index.html", {
            "request": request,
            "fixtures_by_league": grouped,
            "active_page": "dashboard",
            "market_filter": market_filter,
            "outcome_filter": outcome_filter,
            "jobs_enabled": jobs_enabled,
            "analytics_enabled": analytics_on,
            "visitors": visitor_stats(root),
            "unmodeled_today": unmodeled_today_payload(),
            "past_summary": past_summary_payload(),
            "modeled_today": modeled_today,
            "today_str": today_str,
            "next_fixture_date": min(all_dates) if all_dates else "",
            "league_names": LEAGUES,
            "models": model_chips(),
            "job": manager.status(),
            "log_tail": tail,
            "timer_next": timer_next(),
            "error": request.query_params.get("error", ""),
        })

    @app.get("/metrics", response_class=HTMLResponse)
    def metrics_page(request: Request):
        return templates.TemplateResponse(request, "metrics.html", {
            "request": request, "data": metrics_payload(), "job": manager.status(),
            "analytics_enabled": analytics_on, "active_page": "metrics",
        })

    @app.get("/history", response_class=HTMLResponse)
    def history_page(request: Request):
        try:
            limit = int(request.query_params.get("limit", 200))
        except ValueError:
            limit = 200
        league_filter = request.query_params.get("league", "")
        # Segmented tabs: settled_mode=all|settled|pending (legacy ?settled=1 maps to settled).
        # Page defaults to ALL live predictions (settled + pending, latest first).
        settled_param = request.query_params.get("settled")
        settled_mode_q = request.query_params.get("settled_mode")
        if settled_mode_q in ("all", "settled", "pending"):
            settled_mode = settled_mode_q
        elif settled_param in ("1", "true", "on"):
            settled_mode = "settled"
        else:
            settled_mode = "all"
        try:
            offset = int(request.query_params.get("offset", 0))
        except ValueError:
            offset = 0
        market_filter = request.query_params.get("market", "all")
        outcome_filter = request.query_params.get("outcome", "all")
        source_filter = request.query_params.get("source", "live")
        # No-prediction rows are hidden on the page by default (toggle to show).
        show_nopred = request.query_params.get("show_nopred", "") in ("1", "true", "on")
        return templates.TemplateResponse(request, "history.html", {
            "request": request,
            "active_page": "history",
            "show_nopred": show_nopred,
            "data": history_payload(league_filter, False, limit, market_filter, outcome_filter,
                                    source_filter, settled_mode=settled_mode, offset=offset,
                                    hide_nopred=not show_nopred),
            "market_filter": market_filter,
            "outcome_filter": outcome_filter,
            "source_filter": source_filter,
            "league_filter": league_filter,
            "settled_only": settled_mode == "settled",
            "settled_mode": settled_mode,
            "offset": offset,
            "limit": limit,
            "jobs_enabled": jobs_enabled,
            "analytics_enabled": analytics_on,
            "job": manager.status(),
        })

    # ---- API -------------------------------------------------------------
    @app.get("/healthz")
    @app.get("/api/health")
    def health():
        return {"status": "ok", "job": manager.status()}

    @app.get("/api/fixtures")
    def api_fixtures(market: str = "all", outcome: str = "all"):
        grouped = fixtures_payload(market, outcome)
        unmodeled = unmodeled_today_payload()
        return {"leagues": grouped, "count": sum(len(v) for v in grouped.values()),
                "unmodeled_today": unmodeled,
                "unmodeled_today_count": sum(len(v) for v in unmodeled.values())}

    @app.get("/api/metrics")
    def api_metrics():
        return metrics_payload()

    @app.get("/api/history")
    def api_history(league: str = "", settled: bool = False, limit: int = 100,
                    market: str = "all", outcome: str = "all", source: str = "live",
                    settled_mode: str = "", offset: int = 0, hide_nopred: bool = False):
        return history_payload(league, settled, limit, market, outcome, source,
                               settled_mode=settled_mode or None, offset=offset,
                               hide_nopred=hide_nopred)

    def _parse_date_param(raw: str | None, fallback: date) -> str:
        if raw:
            try:
                return date.fromisoformat(raw[:10]).isoformat()
            except ValueError:
                pass
        return fallback.isoformat()

    @app.get("/multibets", response_class=HTMLResponse)
    def multibets_page(request: Request):
        profile = request.query_params.get("profile", "balanced")
        try:
            n_legs = int(request.query_params.get("legs", 4))
        except ValueError:
            n_legs = 4
        include_hybrid = request.query_params.get("hybrid", "1") not in ("0", "false", "off")
        # Page defaults to the next 7 days (today .. today+6) when no range is picked.
        from_date = _parse_date_param(request.query_params.get("from_date"), date.fromisoformat(_today_sast()))
        to_date = _parse_date_param(request.query_params.get("to_date"), date.fromisoformat(_today_sast()) + timedelta(days=6))
        result = build_multibets(upcoming_rows(include_hybrid, from_date, to_date),
                                 profile=profile, n_legs=n_legs)
        return templates.TemplateResponse(request, "multibets.html", {
            "request": request, "data": result,
            "profile": profile, "legs": n_legs, "include_hybrid": include_hybrid,
            "from_date": from_date, "to_date": to_date,
            "analytics_enabled": analytics_on, "active_page": "multibets",
        })

    @app.get("/api/multibets")
    def api_multibets(profile: str = "balanced", legs: int = 4, hybrid: bool = True,
                      from_date: str = "", to_date: str = ""):
        result = build_multibets(upcoming_rows(hybrid, from_date or None, to_date or None),
                                 profile=profile, n_legs=legs)
        result["from_date"] = (from_date or _today_sast())[:10]
        result["to_date"] = (to_date or "")[:10] or None
        return result

    @app.get("/api/visitors")
    def api_visitors():
        stats = visitor_stats(root)
        if stats is None:
            return {"configured": False}
        return {"configured": True, **stats}

    @app.get("/api/jobs")
    def api_jobs():
        return {"current": manager.status(),
                "history": [j.as_dict() for j in manager.history[-10:]]}

    @app.get("/api/jobs/{job_id}/log")
    def api_job_log(job_id: str, n: int = 120):
        try:
            return {"job_id": job_id, "lines": manager.log_tail(job_id, n)}
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown job {job_id}")

    def _start(name: str):
        if not jobs_enabled:
            raise HTTPException(status_code=405, detail="jobs are disabled in this read-only deployment")
        try:
            job = manager.start(name)
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown job {name}")
        return job

    @app.post("/api/jobs/fetch-predict")
    def post_fetch_predict():
        return JSONResponse(_start("fetch_predict").as_dict(), status_code=202)

    @app.post("/api/jobs/train")
    def post_train():
        return JSONResponse(_start("train").as_dict(), status_code=202)

    @app.post("/api/jobs/overnight")
    def post_overnight():
        return JSONResponse(_start("overnight").as_dict(), status_code=202)

    @app.post("/api/jobs/settle")
    def post_settle():
        return JSONResponse(_start("settle").as_dict(), status_code=202)

    # HTML form triggers (redirect back to dashboard)
    def _form_start(request: Request, name: str, redirect_to: str = "/"):
        if not jobs_enabled:
            raise HTTPException(status_code=405, detail="jobs are disabled in this read-only deployment")
        try:
            manager.start(name)
            return RedirectResponse(redirect_to, status_code=303)
        except JobBusyError as exc:
            sep = "&" if "?" in redirect_to else "?"
            return RedirectResponse(f"{redirect_to}{sep}error={exc}", status_code=303)

    @app.post("/jobs/fetch-predict")
    def form_fetch_predict(request: Request):
        return _form_start(request, "fetch_predict")

    @app.post("/jobs/train")
    def form_train(request: Request):
        return _form_start(request, "train")

    @app.post("/jobs/overnight")
    def form_overnight(request: Request):
        return _form_start(request, "overnight")

    @app.post("/jobs/settle")
    def form_settle(request: Request):
        return _form_start(request, "settle", redirect_to="/history")

    return app


__all__ = ["create_app", "JobManager", "JobBusyError", "FETCH_PREDICT_DAYS", "_fetch_window", "_run_fetch_predict"]
