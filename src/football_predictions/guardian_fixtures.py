"""Fetch upcoming fixtures from theguardian.com/football/fixtures.

The fixtures index is server-rendered HTML grouped by date -> competition
-> match rows. Each page covers a 3-day window; date pages live at
/football/fixtures/YYYY/Mon/DD. Only competitions with a trained model in
this project are kept (others counted and skipped):

    Premier League -> E0, Championship -> E1, Bundesliga -> D1,
    Serie A -> I1, La Liga -> SP1, Ligue 1 -> F1

Writes the standard fixtures CSV contract (date,league,home,away,time)
consumed by `predict-fixtures`. Guardian team names are written as-is;
canonicalisation to football-data names happens in fixture_ingestion.
Personal/low-volume use: a handful of page fetches per run.
"""

from __future__ import annotations

import re
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

BASE_URL = "https://www.theguardian.com/football/fixtures"
USER_AGENT = "football-predictions/0.1 (personal research; https://www.theguardian.com/football/fixtures)"

GUARDIAN_LEAGUES = {
    "premier league": "E0",
    "championship": "E1",
    "league one": "E2",
    "bundesliga": "D1",
    "serie a": "I1",
    "la liga": "SP1",
    "ligue 1": "F1",
}
PAGE_WINDOW_DAYS = 3


def page_url(d: date) -> str:
    return f"{BASE_URL}/{d.year}/{d.strftime('%b')}/{d.day:02d}"


def fetch_page(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="ignore")


_DATE_RE = re.compile(r"([A-Z][a-z]+day, \d{1,2} [A-Z][a-z]+ \d{4})")


def _parse_h2_date(text: str) -> date | None:
    m = _DATE_RE.search(text)
    if not m:
        return None
    try:
        return pd.Timestamp(m.group(1)).date()
    except Exception:
        return None


def parse_fixtures_html(html: str) -> pd.DataFrame:
    """Parse one fixtures page: columns date, competition, home, away, time (HH:MM)."""
    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict] = []
    current_date: date | None = None
    current_comp: str | None = None
    for el in soup.find_all(["h2", "h3", "li"]):
        if el.name == "h2":
            d = _parse_h2_date(el.get_text(" ", strip=True))
            if d is not None:
                current_date = d
                current_comp = None
            continue
        if el.name == "h3":
            link = el.find("a")
            current_comp = (link.get_text(" ", strip=True) if link else el.get_text(" ", strip=True)).strip()
            continue
        # li rows: a match row carries a <time datetime="..."> element.
        time_el = el.find("time")
        if time_el is None or current_date is None or current_comp is None:
            continue
        divs = el.find_all("div", recursive=False)
        if len(divs) < 2:
            divs = el.find_all("div")
        if len(divs) < 2:
            continue
        home = divs[0].get_text(" ", strip=True).strip()
        away = divs[1].get_text(" ", strip=True).strip()
        kickoff = time_el.get("datetime", "")
        hhmm = kickoff[11:16] if len(kickoff) >= 16 and kickoff[10] == "T" else time_el.get_text(" ", strip=True)[:5]
        if home and away:
            rows.append({"date": current_date, "competition": current_comp,
                         "home": home, "away": away, "time": hhmm})
    return pd.DataFrame(rows, columns=["date", "competition", "home", "away", "time"])


def fetch_fixtures(days: int = 7, start: date | None = None, leagues: list[str] | None = None,
                   fetcher=fetch_page) -> tuple[pd.DataFrame, dict]:
    """Fetch `days` days of fixtures across the modeled Guardian competitions.

    Returns (fixtures_df with div codes, stats) where stats records
    pages fetched and per-competition skipped counts.
    """
    start = start or date.today()
    end = start + timedelta(days=days - 1)
    wanted = set(leagues) if leagues else None
    frames: list[pd.DataFrame] = []
    stats: dict = {"pages_fetched": 0, "urls": [], "skipped_competitions": {}}
    d = start
    while d <= end:
        url = page_url(d)
        stats["pages_fetched"] += 1
        stats["urls"].append(url)
        page = parse_fixtures_html(fetcher(url))
        if len(page):
            frames.append(page)
        d += timedelta(days=PAGE_WINDOW_DAYS)
    if not frames:
        raise ValueError(f"no fixtures parsed from Guardian pages starting {start}")
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows = all_rows[(all_rows["date"] >= start) & (all_rows["date"] <= end)]

    def to_code(comp: str) -> str | None:
        return GUARDIAN_LEAGUES.get(" ".join(str(comp).lower().split()))

    all_rows["league"] = all_rows["competition"].map(to_code)
    skipped = all_rows[all_rows["league"].isna()]
    for comp, n in skipped.groupby("competition").size().items():
        stats["skipped_competitions"][str(comp)] = int(n)
    kept = all_rows[all_rows["league"].notna()].copy()
    if wanted is not None:
        kept = kept[kept["league"].isin(wanted)]
    kept = kept.drop_duplicates(subset=["date", "league", "home", "away"], keep="first")
    kept = kept[["date", "league", "home", "away", "time"]].sort_values(["date", "league", "time"], kind="stable")
    stats["fixtures_kept"] = int(len(kept))
    # Rows in competitions without a model: kept in stats (not predicted) so
    # callers can still list e.g. today's Europa/Conference games.
    skipped_rows = (skipped[["date", "competition", "home", "away", "time"]]
                    .drop_duplicates(subset=["date", "competition", "home", "away"], keep="first")
                    .sort_values(["date", "competition", "time"], kind="stable")
                    .reset_index(drop=True))
    stats["skipped_fixtures"] = skipped_rows
    return kept.reset_index(drop=True), stats


UNMODELED_COLUMNS = ["date", "competition", "home", "away", "time"]


def filter_today_unmodeled(skipped: pd.DataFrame | None, press_day: date) -> pd.DataFrame:
    """Rows from `skipped_fixtures` dated exactly `press_day` (the day Fetch was pressed)."""
    if skipped is None or len(skipped) == 0 or "date" not in skipped.columns:
        return pd.DataFrame(columns=UNMODELED_COLUMNS)
    out = skipped.copy()
    for col in UNMODELED_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    out = out[pd.to_datetime(out["date"]).dt.date == press_day]
    return out[UNMODELED_COLUMNS].sort_values(["competition", "time"], kind="stable").reset_index(drop=True)


def write_today_unmodeled_csv(skipped: pd.DataFrame | None, press_day: date, path: Path) -> Path:
    """Write press-day unmodeled fixtures (header-only when none) for dashboard listing."""
    out = filter_today_unmodeled(skipped, press_day)
    formatted = out.copy()
    if len(formatted):
        formatted["date"] = pd.to_datetime(formatted["date"]).dt.strftime("%Y-%m-%d")
    path.parent.mkdir(parents=True, exist_ok=True)
    formatted.to_csv(path, index=False)
    return path


RESULTS_COLUMNS = ["date", "competition", "home", "away", "home_goals", "away_goals"]


RESULTS_BASE_URL = "https://www.theguardian.com/football/results"


def results_page_url(d: date) -> str:
    return f"{RESULTS_BASE_URL}/{d.year}/{d.strftime('%b')}/{d.day:02d}"


def parse_results_html(html: str) -> pd.DataFrame:
    """Parse a Guardian results page: columns date, competition, home, away, goals.

    Row structure (verified live): li > a > span(status, e.g. FT) + div(home span)
    + span(score: home-goals span, separator, away-goals span) + div(away text).
    Rows without a numeric score (not yet played) are skipped. Duplicate
    competition blocks on the page may repeat a match; callers dedupe.
    """
    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict] = []
    current_date: date | None = None
    current_comp: str | None = None
    for el in soup.find_all(["h2", "h3", "li"]):
        if el.name == "h2":
            d = _parse_h2_date(el.get_text(" ", strip=True))
            if d is not None:
                current_date = d
                current_comp = None
            continue
        if el.name == "h3":
            link = el.find("a")
            current_comp = (link.get_text(" ", strip=True) if link else el.get_text(" ", strip=True)).strip()
            continue
        if current_date is None or current_comp is None:
            continue
        a = el.find("a")
        if a is None:
            continue
        divs = a.find_all("div", recursive=False)
        spans = a.find_all("span", recursive=False)
        if len(divs) < 2 or len(spans) < 2:
            continue
        score_texts = [s.get_text(" ", strip=True) for s in spans[1].find_all("span")]
        score_texts = [t for t in score_texts if t]
        if len(score_texts) != 2 or not all(t.lstrip("-").isdigit() for t in score_texts):
            continue
        home_span = divs[0].find("span")
        home = (home_span.get_text(" ", strip=True) if home_span else divs[0].get_text(" ", strip=True)).strip()
        away = divs[1].get_text(" ", strip=True).strip()
        if home and away:
            rows.append({"date": current_date, "competition": current_comp, "home": home, "away": away,
                         "home_goals": int(score_texts[0]), "away_goals": int(score_texts[1])})
    return pd.DataFrame(rows, columns=RESULTS_COLUMNS)


def fetch_results_for_date(d: date, fetcher=fetch_page) -> pd.DataFrame:
    """Played results for one date (page covers d, d-1, d-2; filtered to d, deduped)."""
    page = parse_results_html(fetcher(results_page_url(d)))
    if not len(page):
        return page
    page = page[pd.to_datetime(page["date"]).dt.date == d]
    return (page.drop_duplicates(subset=["date", "competition", "home", "away"], keep="first")
            .sort_values(["competition", "home"], kind="stable").reset_index(drop=True))


def write_fixtures_csv(fixtures: pd.DataFrame, path: Path) -> Path:
    out = fixtures.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out = out[["date", "league", "home", "away", "time"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path
