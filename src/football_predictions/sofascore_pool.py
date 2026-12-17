"""SofaScore-derived rating pool for countries football-data.co.uk lacks.

The hybrid rating pool (hybrid.py) is built from football-data files, which
do not cover several smaller European leagues (Cyprus, Croatia, Serbia,
Czechia, Bulgaria, Lithuania, Latvia, Bosnia, Albania, Kazakhstan, Georgia,
Gibraltar, Andorra). Teams from those countries were Tier C (no prediction)
in European cup games. This module derives equivalent attack/defence
ratings from SofaScore league standings (matches, goals for/against per
team over recent seasons, recency-weighted), cached as CSVs under
<data_root>/sofascore-standings/. Existing pool ratings always win during
the merge in hybrid.build_ratings; SofaScore fetch failures degrade to
"ratings unavailable" and never break predictions.

Ratings semantics match hybrid.fit_poisson params: lambda = mu * exp(att_h
+ dfn_a), so att > 0 = scores more than league average, dfn < 0 = concedes
less. Aggregate approximation: att = log(gf_per_match / league_avg) and
dfn = log(ga_per_match / league_avg), shrunk toward 0 for small samples.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .player_data import API_BASE, _get_json

# Top-flight SofaScore unique-tournament ids for football-data-missing
# countries (verified 2026-12-17 via search/team tournament endpoints).
TOURNAMENTS: dict[str, int] = {
    "CYP": 171,   # Cyprus League by Stoiximan
    "HRV": 170,   # HNL
    "SRB": 210,   # Mozzart Bet Superliga
    "CZE": 172,   # Czech First League
    "BUL": 247,   # Parva Liga
    "LTU": 198,   # TOPLYGA (A Lyga)
    "LVA": 197,   # Virsliga
    "BIH": 222,   # WWIN Liga BiH
    "ALB": 720,   # Abissnet Superiore
    "KAZ": 682,   # Kazakhstan Premier League
    "GEO": 704,   # Erovnuli Liga
    "GIB": 1542,  # Gibraltar Football League
    "AND": 742,   # Primera Divisio
    "E3": 25,     # England League Two (pool-only; not a modeled GBM league)
    "ROU": 152,   # SuperLiga Romaniei (fills Craiova-type name gaps in ROU pool)
}
N_SEASONS = 6            # recent seasons per league (incl. current partial)
SEASON_DECAY = 0.8       # weight multiplier per season going back
SHRINKAGE_MATCHES = 25.0  # matches-equivalent prior pulling ratings to 0
RATING_CLAMP = 1.5
REQUEST_DELAY = 1.0


def _cache_path(data_root: Path, code: str, season_start: int) -> Path:
    return Path(data_root) / "sofascore-standings" / f"{code}-{season_start}.csv"


def season_id_map(code: str) -> dict[int, int]:
    """{season_start_year: sofascore season id} for one pool league code."""
    tid = TOURNAMENTS[code]
    data = _get_json(f"{API_BASE}/unique-tournament/{tid}/seasons")
    out: dict[int, int] = {}
    for s in data.get("seasons", []):
        head = str(s.get("year", "")).split("/")[0].strip()
        try:
            start = int(head)
        except ValueError:
            continue
        if start < 100:  # "25/26" style
            start = 2000 + start if start < 70 else 1900 + start
        out[start] = int(s["id"])
    return out


def parse_standings_payload(payload: dict) -> list[dict]:
    """Flatten one /standings/total payload into plain rows (pure, testable)."""
    rows = []
    for group in payload.get("standings") or []:
        for r in group.get("rows") or []:
            team = (r.get("team") or {}).get("name")
            if not team or r.get("matches") is None:
                continue
            rows.append({
                "team": team,
                "matches": float(r.get("matches") or 0),
                "gf": float(r.get("scoresFor") or 0),
                "ga": float(r.get("scoresAgainst") or 0),
            })
    return rows


def fetch_standings(code: str, season_start: int, data_root: Path,
                    season_ids: dict[int, int] | None = None) -> pd.DataFrame:
    """Standings for one league-season, CSV-cached under data_root/sofascore-standings/."""
    cache = _cache_path(Path(data_root), code, season_start)
    if cache.exists() and cache.stat().st_size > 0:
        return pd.read_csv(cache)
    season_ids = season_ids or season_id_map(code)
    sid = season_ids.get(season_start)
    if sid is None:
        return pd.DataFrame(columns=["team", "matches", "gf", "ga"])
    tid = TOURNAMENTS[code]
    payload = _get_json(f"{API_BASE}/unique-tournament/{tid}/season/{sid}/standings/total")
    df = pd.DataFrame(parse_standings_payload(payload))
    if len(df):
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
        print(f"sofascore-pool {code} {season_start}: {len(df)} teams", flush=True)
    return df


def aggregate_ratings(season_frames: list[tuple[str, int, pd.DataFrame, float]]
                      ) -> dict[str, tuple[str, float, float]]:
    """{(team: (code, att, dfn))} from weighted standings aggregates.

    season_frames: [(code, season_start, standings_df, weight), ...].
    Per (code, team): weighted GF/GA per match vs that league's weighted
    average, log-transformed and shrunk by matches/(matches+25).
    """
    out: dict[str, tuple[str, float, float]] = {}
    by_code: dict[str, list[tuple[pd.DataFrame, float]]] = {}
    for code, _year, df, weight in season_frames:
        if df is not None and len(df):
            by_code.setdefault(code, []).append((df, float(weight)))
    for code, parts in by_code.items():
        totals: dict[str, tuple[float, float, float]] = {}  # team -> (matches, gf, ga) weighted
        lg_matches = lg_gf = 0.0
        for df, w in parts:
            for r in df.itertuples():
                m, gf, ga = float(r.matches) * w, float(r.gf) * w, float(r.ga) * w
                tm, tgf, tga = totals.get(str(r.team), (0.0, 0.0, 0.0))
                totals[str(r.team)] = (tm + m, tgf + gf, tga + ga)
                lg_matches += m
                lg_gf += gf
        if lg_matches <= 0:
            continue
        avg = lg_gf / lg_matches  # goals per team-match (both sides counted via GF sum)
        # scoresFor summed over teams = goals per match * matches * ... each
        # match contributes its goals once to GF totals, so per-team-match
        # average goals = lg_gf / lg_matches where lg_matches sums team-matches.
        for team, (m, gf, ga) in totals.items():
            if m <= 0 or avg <= 0:
                continue
            shrink = m / (m + SHRINKAGE_MATCHES)
            att = float(np.clip(shrink * np.log((gf / m) / avg), -RATING_CLAMP, RATING_CLAMP))
            dfn = float(np.clip(shrink * np.log((ga / m) / avg), -RATING_CLAMP, RATING_CLAMP))
            out.setdefault(team, (code, att, dfn))
    return out


def load_sofascore_ratings(data_root: Path) -> dict[str, tuple[str, float, float]]:
    """{raw_team_name: (code, att, dfn)} for all SofaScore pool leagues.

    Uses cached standings when present (any cached seasons); fetches the
    latest N_SEASONS seasons per league only when a league has <3 cached
    seasons AND fetching is enabled: either the cache directory already
    exists (a previously fetched pool) or SOFASCORE_POOL_FETCH=1. This
    keeps tests and fresh checkouts offline/fast (pool-only ratings) while
    the daily/weekly services opt in via env. Per-league failures degrade
    to that league's cache (possibly empty) — never raises.
    """
    data_root = Path(data_root)
    cache_dir = data_root / "sofascore-standings"
    fetch_missing = os.environ.get("SOFASCORE_POOL_FETCH") == "1" or cache_dir.exists()
    frames: list[tuple[str, int, pd.DataFrame, float]] = []
    for code in TOURNAMENTS:
        cached_years = sorted(
            int(p.stem.split("-")[1]) for p in cache_dir.glob(f"{code}-*.csv")
            if p.stem.split("-")[1].isdigit()) if cache_dir.exists() else []
        years = cached_years
        if len(years) < 3 and fetch_missing:
            try:
                smap = season_id_map(code)
                years = sorted(smap)[-N_SEASONS:]
            except Exception as exc:
                print(f"  ! sofascore-pool seasons {code}: {exc} — using cache only")
                years = cached_years
        else:
            smap = {}
        # Recency weights: newest season 1.0, decay per step back.
        for i, year in enumerate(sorted(years, reverse=True)):
            weight = SEASON_DECAY ** i
            try:
                df = fetch_standings(code, year, data_root, smap or None)
            except Exception as exc:
                print(f"  ! sofascore-pool {code} {year}: {exc} — skipped")
                continue
            if len(df):
                frames.append((code, year, df, weight))
            time.sleep(REQUEST_DELAY)
    return aggregate_ratings(frames)
