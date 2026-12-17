"""Player-strength data from SofaScore's public JSON API (feature set v4).

SofaScore season player statistics (rating, minutes, appearances, goals,
assists) per league-season. Ratings exist from ~2019/20. For each target
season we use ONLY the prior season's stats (minutes-weighted mean player
rating per team, centered on that league-season's weighted mean), so the
feature cannot leak current-season information. Promoted teams missing from
the div's prior season fall back to their feeder-league table (E0<-E1,
E1<-E2), centered within the feeder season.

Transport: urllib with browser headers, polite spacing, retries on
403/429/5xx; falls back to curl when available (some egresses fingerprint
Python TLS). Responses are cached as CSVs under <data_root>/sofascore/.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from .fixture_ingestion import canonical_team

# www.sofascore.com rate-limits bursty IPs hard (403s); api.sofavpn.com is
# a mirror of the same API that does not share that throttle. Override with
# SOFASCORE_HOST=www.sofascore.com if the mirror ever goes away.
API_BASE = f"https://{os.environ.get('SOFASCORE_HOST', 'api.sofavpn.com')}/api/v1"
# SofaScore unique-tournament ids for the modeled divisions plus feeder
# leagues used for promoted teams (E3 League Two, SP2, D2, F2, B2 Challenger).
TOURNAMENT_IDS = {
    "E0": 17, "E1": 18, "E2": 24, "SP1": 8, "D1": 35,
    "I1": 23, "F1": 34, "N1": 37, "B1": 38, "P1": 238,
    "E3": 25, "SP2": 54, "D2": 44, "F2": 182, "B2": 9,
}
# Fallback divisions for promoted teams (prior-season strength often lives
# in the feeder league; E2 also falls back to E1 for relegated clubs).
FEEDER_CHAIN: dict[str, list[str]] = {
    "E0": ["E1"], "E1": ["E2"], "E2": ["E3", "E1"],
    "SP1": ["SP2"], "D1": ["D2"], "F1": ["F2"], "B1": ["B2"],
}
MIN_MINUTES = 450          # ~5 full matches: enough signal, excludes cameos
FIRST_RATING_SEASON = 2019  # season start year; ratings are null before this
FIELDS = "rating,minutesPlayed,appearances,goals,assists,expectedGoals,expectedAssists"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "application/json",
    "Referer": "https://www.sofascore.com/",
}
REQUEST_DELAY = 1.5  # SofaScore throttles bursty IPs with 403s; pace pages


def _get_json(url: str, retries: int = 3) -> dict:
    """GET JSON via curl when available (its TLS fingerprint passes
    SofaScore's bot checks; Python urllib gets 403-throttled on this
    egress). SofaScore rate-limits bursts per IP, so failures back off
    hard (15s/30s/60s) instead of hammering with retries."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            proc = subprocess.run(
                ["curl", "-s", "-f", "-A", _HEADERS["User-Agent"],
                 "-H", f"Accept: {_HEADERS['Accept']}",
                 "-H", f"Referer: {_HEADERS['Referer']}", url],
                capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                raise RuntimeError(f"curl rc={proc.returncode}: {proc.stderr[:200]}")
            return json.loads(proc.stdout)
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(15.0 * (2 ** attempt))
    try:
        req = urllib.request.Request(url, headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"SofaScore fetch failed for {url}: {last_exc or exc}") from exc


def _season_id_map(div: str) -> dict[int, int]:
    """{season_start_year: sofascore season id} for a division's tournament."""
    tid = TOURNAMENT_IDS[div]
    data = _get_json(f"{API_BASE}/unique-tournament/{tid}/seasons")
    out: dict[int, int] = {}
    for s in data.get("seasons", []):
        year = str(s.get("year", ""))
        head = year.split("/")[0].strip()
        try:
            start = int(head)
        except ValueError:
            continue
        if start < 100:  # "24/25" style
            start = 2000 + start if start < 70 else 1900 + start
        out[start] = int(s["id"])
    return out


def parse_stats_payload(payload: dict) -> list[dict]:
    """Flatten one /statistics page into plain rows (pure, testable)."""
    rows = []
    for r in payload.get("results", []):
        player = (r.get("player") or {}).get("name")
        team = (r.get("team") or {}).get("name")
        if not player or not team:
            continue
        rows.append({
            "player": player, "team": team,
            "rating": r.get("rating"),
            "minutes": r.get("minutesPlayed"),
            "appearances": r.get("appearances"),
            "goals": r.get("goals"), "assists": r.get("assists"),
            "xG": r.get("expectedGoals"), "xA": r.get("expectedAssists"),
        })
    return rows


def fetch_season_stats(div: str, season_start_year: int, data_root: Path,
                       season_ids: dict[int, int] | None = None) -> pd.DataFrame:
    """Player season stats for one division-season, CSV-cached under data_root/sofascore/."""
    cache = Path(data_root) / "sofascore" / f"{div}-{season_start_year}.csv"
    if cache.exists() and cache.stat().st_size > 0:
        return pd.read_csv(cache)
    if season_start_year < FIRST_RATING_SEASON or div not in TOURNAMENT_IDS:
        return pd.DataFrame()
    season_ids = season_ids or _season_id_map(div)
    sid = season_ids.get(season_start_year)
    if sid is None:
        return pd.DataFrame()
    tid = TOURNAMENT_IDS[div]
    rows: list[dict] = []
    offset = 0
    while True:
        url = (f"{API_BASE}/unique-tournament/{tid}/season/{sid}/statistics"
               f"?limit=100&offset={offset}&order=-minutesPlayed"
               f"&accumulation=total&fields={FIELDS}")
        page = parse_stats_payload(_get_json(url))
        rows.extend(page)
        if len(page) < 100 or offset > 3000:
            break
        offset += 100
        time.sleep(REQUEST_DELAY)
    df = pd.DataFrame(rows)
    if len(df):
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
        print(f"player-data {div} {season_start_year}: {len(df)} players", flush=True)
    return df


def team_strengths(stats: pd.DataFrame, known_teams: set[str],
                   min_minutes: float = MIN_MINUTES) -> dict[str, float]:
    """Minutes-weighted mean player rating per canonical team, centered on
    the (minutes-weighted) league mean. {} when no usable rows."""
    if stats is None or stats.empty or "rating" not in stats.columns:
        return {}
    df = stats.copy()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
    df = df[df["rating"].notna() & (df["minutes"] >= min_minutes)]
    if df.empty:
        return {}
    canon = {}
    for raw in df["team"].astype(str).unique():
        c, status, _ = canonical_team(raw, known_teams)
        if status != "unknown" and c in known_teams:
            canon[raw] = c
    df["team_c"] = df["team"].astype(str).map(canon)
    df = df[df["team_c"].notna()]
    if df.empty:
        return {}
    league_mean = float((df["rating"] * df["minutes"]).sum() / df["minutes"].sum())
    grouped = df.groupby("team_c")
    means = (grouped.apply(lambda g: float((g["rating"] * g["minutes"]).sum() / g["minutes"].sum()),
                           include_groups=False))
    return {str(t): float(v - league_mean) for t, v in means.items()}


def _season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def load_player_strength(div: str, data_root: Path, known_teams: set[str],
                         target_start_years) -> dict[tuple[str, str], float]:
    """{(season_code, team): strength} for target seasons, from prior-season
    SofaScore stats in this div (feeder league fallback for promoted teams).
    Fetch failures degrade to missing entries (feature defaults to 0)."""
    out: dict[tuple[str, str], float] = {}
    season_ids_cache: dict[str, dict[int, int]] = {}

    def table_for(d: str, prior_year: int) -> dict[str, float]:
        if d not in season_ids_cache:
            try:
                season_ids_cache[d] = _season_id_map(d)
            except Exception as exc:
                print(f"  ! player-data seasons {d}: {exc} — strength unavailable")
                season_ids_cache[d] = {}
        try:
            stats = fetch_season_stats(d, prior_year, Path(data_root), season_ids_cache[d])
        except Exception as exc:
            print(f"  ! player-data {d} {prior_year}: {exc} — strength unavailable")
            return {}
        return team_strengths(stats, known_teams)

    for year in sorted({int(y) for y in target_start_years}):
        prior = year - 1
        if prior < FIRST_RATING_SEASON:
            continue
        table = table_for(div, prior)
        for feeder in FEEDER_CHAIN.get(div, []):
            ftable = table_for(feeder, prior)
            for team in sorted(known_teams):
                if team not in table and team in ftable:
                    table[team] = ftable[team]
        code = _season_code(year)
        for team, value in table.items():
            out[(code, team)] = value
    return out
