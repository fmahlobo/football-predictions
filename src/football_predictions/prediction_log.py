"""Live prediction ledger: every prediction made before kickoff, then settled.

`prediction_log.csv` (project root by default) is append-only in spirit:
rows are added by Fetch + predict / predict-fixtures *before* kickoff
(landing later than kickoff is refused, so the record cannot leak the
result), deduped by fixture, and their actual-goals columns are filled in
afterwards by `backfill_results`. `evaluate_ledger` summarises how the
recorded predictions actually performed (accuracy / log-loss / RPS / BTTS,
using the same definitions as metrics.compute_metrics).
"""

from __future__ import annotations

from datetime import date, datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

from .fixture_ingestion import _norm, canonical_team

LEDGER_COLUMNS = [
    "date", "time", "league", "competition", "home", "away",
    "source", "tier", "model_kind", "trained_through", "prediction_made_at",
    "pH", "pD", "pA", "model_pH", "model_pD", "model_pA",
    "market_pH", "market_pD", "market_pA",
    "pred_1x2", "conf_1x2", "p_btts", "top_score_1", "exp_total_goals",
    "lambda_home", "lambda_away",
    "odds_median_h", "odds_median_d", "odds_median_a",
    "actual_home_goals", "actual_away_goals", "actual_outcome",
]

EPS = 1e-15
_OUTCOME_IDX = {"H": 0, "D": 1, "A": 2}


def _blank_ledger() -> pd.DataFrame:
    df = pd.DataFrame(columns=LEDGER_COLUMNS)
    df["actual_home_goals"] = df["actual_home_goals"].astype("Int64")
    df["actual_away_goals"] = df["actual_away_goals"].astype("Int64")
    return df


def read_ledger(path: Path) -> pd.DataFrame:
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return _blank_ledger()
    df = pd.read_csv(path, low_memory=False)
    for col in LEDGER_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[LEDGER_COLUMNS].copy()
    df["actual_outcome"] = df["actual_outcome"].astype(object)  # all-NaN reads as float; keep letters settable
    df["actual_home_goals"] = pd.to_numeric(df["actual_home_goals"], errors="coerce").astype("Int64")
    df["actual_away_goals"] = pd.to_numeric(df["actual_away_goals"], errors="coerce").astype("Int64")
    return df


def _kickoff(row, now: datetime) -> datetime | None:
    try:
        d = pd.to_datetime(row.get("date")).date()
    except Exception:
        return None
    t_raw = str(row.get("time", "") or "").strip()
    try:
        t = dtime.fromisoformat(t_raw[:5]) if len(t_raw) >= 5 else dtime(23, 59)
    except ValueError:
        t = dtime(23, 59)
    return datetime.combine(d, t)


def _key(row) -> tuple[str, str, str, str, str]:
    return tuple(str(row.get(c, "") or "") for c in ("date", "league", "competition", "home", "away"))


def append_predictions(rows: pd.DataFrame, path: Path, now: datetime | None = None) -> tuple[int, int]:
    """Append pre-kickoff prediction rows not already in the ledger.

    Returns (appended, skipped). Skipped counts duplicates already logged
    plus rows whose kickoff is not after `now` (late logging refused).
    """
    now = now or datetime.now()
    path = Path(path)
    existing = read_ledger(path)
    seen = {_key(r) for _, r in existing.iterrows()}
    new_rows = []
    skipped = 0
    for _, r in (rows if rows is not None else pd.DataFrame()).iterrows():
        row = {c: r.get(c, np.nan) for c in LEDGER_COLUMNS}
        if pd.notna(row.get("date")):
            try:
                row["date"] = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")
            except Exception:
                skipped += 1
                continue
        if not row.get("league") and row.get("competition"):
            row["league"] = row["competition"]
        if not row.get("competition"):
            row["competition"] = row.get("league", "")
        ko = _kickoff(row, now)
        if ko is None or ko <= now:
            skipped += 1
            continue
        if not row.get("prediction_made_at"):
            row["prediction_made_at"] = now.isoformat(timespec="seconds")
        k = _key(row)
        if k in seen:
            skipped += 1
            continue
        seen.add(k)
        new_rows.append(row)
    if new_rows:
        combined = pd.concat([existing, pd.DataFrame(new_rows, columns=LEDGER_COLUMNS)],
                             ignore_index=True)
        combined["actual_outcome"] = combined["actual_outcome"].astype(object)
        combined["actual_home_goals"] = pd.to_numeric(
            combined["actual_home_goals"], errors="coerce").astype("Int64")
        combined["actual_away_goals"] = pd.to_numeric(
            combined["actual_away_goals"], errors="coerce").astype("Int64")
        combined = combined.sort_values(["date", "competition", "home"], kind="stable").reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(path, index=False)
    elif not path.exists():
        # All rows skipped (late/duplicate): still materialise an empty
        # ledger so later reads (e.g. /history on a fresh checkout) don't
        # crash with FileNotFoundError.
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=LEDGER_COLUMNS).to_csv(path, index=False)
    return len(new_rows), skipped


def build_backtest_history(clean_dir: Path, out_path: Path | None = None) -> int:
    """Slim the walk-forward backtest predictions down to ledger format.

    Reads <clean_dir>/predictions.csv (one row per out-of-sample match with
    actuals) and writes LEDGER_COLUMNS rows (source/tier='backtest') to
    <clean_dir>/backtest_history.csv so /history can show the model's full
    prediction history alongside the live ledger. Returns row count.
    """
    clean_dir = Path(clean_dir)
    src = clean_dir / "predictions.csv"
    if not src.exists():
        raise FileNotFoundError(f"backtest predictions not found: {src} (run a backtest first)")
    df = pd.read_csv(src, low_memory=False)
    for required in ("date", "league", "homeTeam", "awayTeam", "pH", "pD", "pA"):
        if required not in df.columns:
            raise ValueError(f"predictions.csv missing required column {required!r}")
    def col(name, default=np.nan):
        return df[name] if name in df.columns else default
    probs = df[["pH", "pD", "pA"]].apply(pd.to_numeric, errors="coerce")
    pred_1x2 = col("pred_1x2")
    if not isinstance(pred_1x2, pd.Series):
        pred_1x2 = pd.Series(np.array(["H", "D", "A"])[probs.to_numpy().argmax(axis=1)], index=df.index)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
        "time": col("time", ""),
        "league": df["league"],
        "competition": col("leagueName", df["league"]),
        "home": df["homeTeam"], "away": df["awayTeam"],
        "source": "backtest", "tier": "backtest", "model_kind": "walk_forward",
        "trained_through": "", "prediction_made_at": "",
        "pH": probs["pH"], "pD": probs["pD"], "pA": probs["pA"],
        "model_pH": col("pH_pois", probs["pH"]), "model_pD": col("pD_pois", probs["pD"]),
        "model_pA": col("pA_pois", probs["pA"]),
        "market_pH": col("mkt_pH"), "market_pD": col("mkt_pD"), "market_pA": col("mkt_pA"),
        "pred_1x2": pred_1x2,
        "conf_1x2": col("conf_1x2", probs.max(axis=1)),
        "p_btts": col("p_btts"),
        "top_score_1": col("top_score_1", ""),
        "exp_total_goals": col("exp_total_goals", col("tg_poisson")),
        "lambda_home": col("exp_goals_home"), "lambda_away": col("exp_goals_away"),
        "odds_median_h": np.nan, "odds_median_d": np.nan, "odds_median_a": np.nan,
        "actual_home_goals": pd.to_numeric(col("fullTimeHomeGoals"), errors="coerce").astype("Int64"),
        "actual_away_goals": pd.to_numeric(col("fullTimeAwayGoals"), errors="coerce").astype("Int64"),
        "actual_outcome": col("fullTimeResult"),
    })
    out_path = Path(out_path) if out_path else clean_dir / "backtest_history.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return len(out)


def _outcome(hg: int, ag: int) -> str:
    return "H" if hg > ag else ("A" if ag > hg else "D")


def _domestic_index(data_root: Path, codes: list[str]) -> tuple[dict, set[str]]:
    from . import data as data_mod

    index: dict[tuple[str, str, str], tuple[int, int]] = {}
    teams: set[str] = set()
    for code in codes:
        try:
            played, _ = data_mod.split_played_fixtures(data_mod.load_league(code, Path(data_root)))
        except Exception:
            continue
        for r in played.itertuples():
            teams.add(str(r.homeTeam)); teams.add(str(r.awayTeam))
            key = (str(pd.to_datetime(r.date).date()), _norm(str(r.homeTeam)), _norm(str(r.awayTeam)))
            index[key] = (int(r.fullTimeHomeGoals), int(r.fullTimeAwayGoals))
    return index, teams


def _guardian_index(dates: list[date], fetcher) -> tuple[dict, set[str]]:
    from .guardian_fixtures import fetch_results_for_date

    index: dict[tuple[str, str, str], tuple[int, int]] = {}
    teams: set[str] = set()
    for d in dates:
        try:
            page = fetch_results_for_date(d, fetcher=fetcher)
        except Exception as exc:
            print(f"  ! guardian results {d}: {exc}")
            continue
        for r in page.itertuples():
            teams.add(str(r.home)); teams.add(str(r.away))
            key = (str(pd.to_datetime(r.date).date()), _norm(str(r.home)), _norm(str(r.away)))
            index[key] = (int(r.home_goals), int(r.away_goals))
    return index, teams


def _resolve(name: str, known: set[str]) -> str:
    canon, status, _ = canonical_team(str(name), known)
    if status in ("exact", "alias"):
        return canon
    # Last resort for results matching: unique token-subset match either way
    # (e.g. ledger "AE Pafos" vs results "Pafos", ledger "Viktoria" vs "Viktoria Plzen").
    raw_tokens = set(_norm(str(name)).split())
    cands = [t for t in known
             if set(_norm(t).split()) <= raw_tokens or raw_tokens <= set(_norm(t).split())]
    return cands[0] if len(cands) == 1 else str(name)


def backfill_results(path: Path, data_root: Path, fetcher=None, today: date | None = None) -> int:
    """Fill actual goals/outcome for logged fixtures already played. Returns newly settled count."""
    from .config import LEAGUES
    from .guardian_fixtures import fetch_page

    path = Path(path)
    df = read_ledger(path)
    if not len(df):
        return 0
    today = today or date.today()
    pending_idx = [i for i, r in df.iterrows()
                   if pd.isna(r.get("actual_outcome")) or str(r.get("actual_outcome")) in ("", "nan", "None")]
    pending_idx = [i for i in pending_idx
                   if str(df.at[i, "date"])[:10] <= today.isoformat()]
    if not pending_idx:
        return 0
    codes = sorted({str(df.at[i, "league"]) for i in pending_idx} & set(LEAGUES))
    dom_index, dom_teams = _domestic_index(Path(data_root), codes)

    settled: dict[int, tuple[int, int]] = {}
    for i in pending_idx:
        r = df.loc[i]
        key = (str(r["date"])[:10], _norm(_resolve(str(r["home"]), dom_teams)),
               _norm(_resolve(str(r["away"]), dom_teams)))
        if key in dom_index:
            settled[i] = dom_index[key]

    remaining_dates = sorted({date.fromisoformat(str(df.at[i, "date"])[:10])
                              for i in pending_idx if i not in settled})
    if remaining_dates:
        g_index, g_teams = _guardian_index(remaining_dates, fetcher or fetch_page)
        for i in pending_idx:
            if i in settled:
                continue
            r = df.loc[i]
            for home_cand in (_norm(str(r["home"])), _norm(_resolve(str(r["home"]), g_teams))):
                for away_cand in (_norm(str(r["away"])), _norm(_resolve(str(r["away"]), g_teams))):
                    key = (str(r["date"])[:10], home_cand, away_cand)
                    if key in g_index:
                        settled[i] = g_index[key]
                        break
                if i in settled:
                    break

    for i, (hg, ag) in settled.items():
        df.at[i, "actual_home_goals"] = hg
        df.at[i, "actual_away_goals"] = ag
        df.at[i, "actual_outcome"] = _outcome(hg, ag)
    if settled:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return len(settled)


def _group_metrics(sub: pd.DataFrame, settled: pd.DataFrame) -> dict:
    out = {"n_predictions": int(len(sub)), "n_settled": int(len(settled)),
           "accuracy": np.nan, "logloss": np.nan, "logloss_model": np.nan,
           "rps": np.nan, "btts_logloss": np.nan}
    if not len(settled):
        return out
    p = settled[["pH", "pD", "pA"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(p).all(axis=1) & (p.sum(axis=1) > 0)
    if ok.any():
        p = np.clip(p[ok], EPS, 1)
        p = p / p.sum(axis=1, keepdims=True)
        y = settled["actual_outcome"].astype(str).map(_OUTCOME_IDX).to_numpy()[ok]
        valid = ~pd.isna(y)
        if valid.any():
            p, y = p[valid], y[valid].astype(int)
            out["accuracy"] = float((p.argmax(axis=1) == y).mean())
            out["logloss"] = float(-np.log(p[np.arange(len(y)), y]).mean())
            onehot = np.eye(3)[y]
            out["rps"] = float((((p.cumsum(1) - onehot.cumsum(1)) ** 2).sum(1)).mean())
    if "model_pH" in settled.columns:
        mp = settled[["model_pH", "model_pD", "model_pA"]].apply(
            pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        okm = np.isfinite(mp).all(axis=1) & (mp.sum(axis=1) > 0)
        if okm.any():
            mp = np.clip(mp[okm], EPS, 1)
            mp = mp / mp.sum(axis=1, keepdims=True)
            ym = settled["actual_outcome"].astype(str).map(_OUTCOME_IDX).to_numpy()[okm]
            valid = ~pd.isna(ym)
            if valid.any():
                mp, ym = mp[valid], ym[valid].astype(int)
                out["logloss_model"] = float(-np.log(mp[np.arange(len(ym)), ym]).mean())
    if "p_btts" in settled.columns and "actual_home_goals" in settled.columns:
        pb = pd.to_numeric(settled["p_btts"], errors="coerce")
        hg = pd.to_numeric(settled["actual_home_goals"], errors="coerce")
        ag = pd.to_numeric(settled["actual_away_goals"], errors="coerce")
        okb = pb.notna() & hg.notna() & ag.notna()
        if okb.any():
            pb = np.clip(pb[okb].to_numpy(dtype=float), EPS, 1 - EPS)
            yb = ((hg[okb] > 0) & (ag[okb] > 0)).astype(float).to_numpy()
            out["btts_logloss"] = float(-(yb * np.log(pb) + (1 - yb) * np.log(1 - pb)).mean())
    return out


def evaluate_ledger(path: Path) -> pd.DataFrame:
    """Summary rows: ALL, per league/competition, per tier (settled predictions only for metrics)."""
    cols = ["scope", "league", "tier", "n_predictions", "n_settled",
            "accuracy", "logloss", "logloss_model", "rps", "btts_logloss"]
    df = read_ledger(Path(path))
    if not len(df):
        return pd.DataFrame([{"scope": "ALL", "league": "ALL", "tier": "ALL", "n_predictions": 0,
                              "n_settled": 0, "accuracy": np.nan, "logloss": np.nan,
                              "logloss_model": np.nan, "rps": np.nan, "btts_logloss": np.nan}], columns=cols)
    settled_all = df[df["actual_outcome"].isin(["H", "D", "A"])]
    rows = []
    def add(scope, league, tier, sub):
        rows.append({"scope": scope, "league": league, "tier": tier,
                     **_group_metrics(sub, settled_all[settled_all.index.isin(sub.index)])})

    add("ALL", "ALL", "ALL", df)
    for league, sub in df.groupby(df["league"].astype(str)):
        add("league", league, "ALL", sub)
    for tier, sub in df.groupby(df["tier"].astype(str)):
        add("tier", "ALL", tier, sub)
    return pd.DataFrame(rows, columns=cols)
