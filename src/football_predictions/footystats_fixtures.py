"""Fetch upcoming fixtures for the leagues the Guardian feed does not cover:
Eredivisie (N1), Primeira Liga (P1) and Belgian Pro League (B1), from the
FootyStats league fixture pages (footystats.org/<country>/<league>/fixtures).

Each league page lists the full season; rows are filtered to the requested
date window and written in the same CSV contract as the Guardian fetch.
Low-volume personal use (one page per league per run).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd
from bs4 import BeautifulSoup

from .guardian_fixtures import fetch_page

FOOTYSTATS_LEAGUES = {
    "N1": "https://footystats.org/netherlands/eredivisie/fixtures",
    "P1": "https://footystats.org/portugal/liga-nos/fixtures",
    "B1": "https://footystats.org/belgium/pro-league/fixtures",
}


def parse_fixtures_html(html: str, league: str) -> pd.DataFrame:
    """Parse one FootyStats league fixtures page.

    Match rows are <ul class='match row cf z...'> containing a
    <li data-time='unix'> and home/away team links. Returns columns
    date (date), league, home, away, time (HH:MM, UTC as listed).
    """
    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict] = []
    for ul in soup.find_all("ul"):
        classes = ul.get("class") or []
        if "match" not in classes or "row" not in classes:
            continue
        time_li = ul.find("li", attrs={"data-time": True})
        home_a = ul.find("a", class_="home")
        away_a = ul.find("a", class_="away")
        if time_li is None or home_a is None or away_a is None:
            continue
        try:
            when = datetime.fromtimestamp(int(time_li["data-time"]), tz=timezone.utc)
        except (ValueError, TypeError, OSError):
            continue
        home_span = home_a.find("span")
        away_span = away_a.find("span")
        home = (home_span.get_text(" ", strip=True) if home_span else home_a.get_text(" ", strip=True)).strip()
        away = (away_span.get_text(" ", strip=True) if away_span else away_a.get_text(" ", strip=True)).strip()
        if home and away:
            rows.append({"date": when.date(), "league": league, "home": home,
                         "away": away, "time": when.strftime("%H:%M")})
    return pd.DataFrame(rows, columns=["date", "league", "home", "away", "time"])


def fetch_fixtures(days: int = 7, start: date | None = None, leagues: list[str] | None = None,
                   fetcher=fetch_page) -> tuple[pd.DataFrame, dict]:
    """Fetch the next `days` days for the FootyStats-covered modeled leagues."""
    start = start or date.today()
    end = start + timedelta(days=days - 1)
    wanted = set(leagues) if leagues else None
    frames: list[pd.DataFrame] = []
    stats: dict = {"pages_fetched": 0, "urls": []}
    for code, url in FOOTYSTATS_LEAGUES.items():
        if wanted is not None and code not in wanted:
            continue
        stats["pages_fetched"] += 1
        stats["urls"].append(url)
        page = parse_fixtures_html(fetcher(url), code)
        if len(page):
            frames.append(page[(page["date"] >= start) & (page["date"] <= end)])
    if not frames:
        return pd.DataFrame(columns=["date", "league", "home", "away", "time"]), stats
    kept = pd.concat(frames, ignore_index=True)
    kept = kept.drop_duplicates(subset=["date", "league", "home", "away"], keep="first")
    kept = kept.sort_values(["date", "league", "time"], kind="stable").reset_index(drop=True)
    stats["fixtures_kept"] = int(len(kept))
    return kept, stats
