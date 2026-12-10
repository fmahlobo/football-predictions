"""The Odds API (the-odds-api.com) client + consensus pricing.

Free Starter tier: 500 credits/month, cost = markets x regions per league
call (h2h/eu = 1 credit per league). Key from env THE_ODDS_API_KEY only —
never hardcode or commit it. Quota headers (x-requests-remaining) are
tracked and fetching stops before the quota would be exceeded.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .fixture_ingestion import canonical_team

API_BASE = "https://api.the-odds-api.com/v4/sports"
USER_AGENT = "football-predictions/0.1 (personal research)"

SPORT_KEYS = {
    "E0": "soccer_epl",
    "E1": "soccer_efl_champ",
    "E2": "soccer_england_league1",
    "D1": "soccer_germany_bundesliga",
    "I1": "soccer_italy_serie_a",
    "SP1": "soccer_spain_la_liga",
    "F1": "soccer_france_ligue_one",
    "N1": "soccer_netherlands_eredivisie",
    "P1": "soccer_portugal_primeira_liga",
    "B1": "soccer_belgium_first_div",
    # European competitions (hybrid predictions; pseudo-codes, not modeled leagues)
    "UEL": "soccer_uefa_europa_league",
    "UECL": "soccer_uefa_europa_conference_league",
    "UCL": "soccer_uefa_champs_league",
}


class OddsApiError(RuntimeError):
    pass


def _urllib_transport(url: str, headers: dict) -> tuple[object, dict]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data, dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:300]
        raise OddsApiError(f"HTTP {exc.code} from Odds API: {body}") from exc
    except urllib.error.URLError as exc:
        raise OddsApiError(f"Odds API unreachable: {exc.reason}") from exc


def parse_odds_response(events: list[dict], league: str) -> pd.DataFrame:
    """Events JSON -> one row per event with median/best decimal 1X2 prices."""
    rows = []
    for ev in events or []:
        home, away = ev.get("home_team"), ev.get("away_team")
        commence = ev.get("commence_time", "")
        try:
            when = datetime.fromisoformat(str(commence).replace("Z", "+00:00"))
        except ValueError:
            continue
        prices: dict[str, list[float]] = {"h": [], "d": [], "a": []}
        for book in ev.get("bookmakers", []) or []:
            for market in book.get("markets", []) or []:
                if market.get("key") != "h2h":
                    continue
                for outcome in market.get("outcomes", []) or []:
                    name, price = outcome.get("name"), outcome.get("price")
                    if price is None:
                        continue
                    if name == home:
                        prices["h"].append(float(price))
                    elif name == away:
                        prices["a"].append(float(price))
                    elif str(name).lower() == "draw":
                        prices["d"].append(float(price))
        if not (prices["h"] and prices["d"] and prices["a"]):
            continue
        row = {"date": when.astimezone(timezone.utc).date().isoformat(), "league": league,
               "home_team": home, "away_team": away, "n_bookmakers": len(ev.get("bookmakers", []) or [])}
        for side in ("h", "d", "a"):
            row[f"odds_median_{side}"] = float(np.median(prices[side]))
            row[f"odds_best_{side}"] = float(np.max(prices[side]))
        rows.append(row)
    return pd.DataFrame(rows, columns=["date", "league", "home_team", "away_team",
                                       "odds_median_h", "odds_median_d", "odds_median_a",
                                       "odds_best_h", "odds_best_d", "odds_best_a", "n_bookmakers"])


def _key_from_env_file() -> str:
    """Fallback: read THE_ODDS_API_KEY from a project-root .env file (gitignored)."""
    from pathlib import Path

    candidates = [Path(__file__).resolve().parents[2] / ".env", Path.cwd() / ".env"]
    for path in candidates:
        try:
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("THE_ODDS_API_KEY="):
                    value = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if value:
                        return value
        except OSError:
            continue
    return ""


class OddsClient:
    """Stateful client tracking the monthly quota from response headers."""

    def __init__(self, api_key: str | None = None, regions: tuple[str, ...] = ("eu",), transport=None):
        self.api_key = api_key
        if self.api_key is None:
            self.api_key = os.environ.get("THE_ODDS_API_KEY", "") or _key_from_env_file()
        self.regions = tuple(regions)
        self.transport = transport or _urllib_transport
        self.remaining: int | None = None
        self.used: int | None = None

    @property
    def cost_per_call(self) -> int:
        return len(self.regions)  # h2h only: markets(1) x regions

    def fetch_league(self, league_code: str) -> pd.DataFrame:
        if not self.api_key:
            raise OddsApiError("THE_ODDS_API_KEY is not set — register free at https://the-odds-api.com "
                               "and export THE_ODDS_API_KEY in your shell")
        if self.remaining is not None and self.remaining < self.cost_per_call:
            raise OddsApiError(f"Odds API quota guard: {self.remaining} credits left, "
                               f"next call costs {self.cost_per_call} — skipping")
        sport = SPORT_KEYS.get(league_code)
        if sport is None:
            raise OddsApiError(f"no Odds API sport key for league {league_code}")
        params = urllib.parse.urlencode({
            "regions": ",".join(self.regions), "markets": "h2h", "oddsFormat": "decimal",
        })
        url = f"{API_BASE}/{sport}/odds/?{params}"
        data, headers = self.transport(url, {"x-api-key": self.api_key, "User-Agent": USER_AGENT})
        headers_l = {str(k).lower(): v for k, v in (headers or {}).items()}
        if "x-requests-remaining" in headers_l:
            try:
                self.remaining = int(headers_l["x-requests-remaining"])
                self.used = int(headers_l.get("x-requests-used", 0))
            except ValueError:
                pass
        return parse_odds_response(data, league_code)


def attach_odds_to_row(row: dict, odds_df: pd.DataFrame, known_teams: set[str]) -> dict:
    """Match one prediction row to an Odds API event; adds odds/edge columns in place."""
    date_str = str(row["date"])[:10]
    for ev in odds_df.itertuples():
        if str(ev.date) != date_str:
            continue
        ch, sh, _ = canonical_team(str(ev.home_team), known_teams)
        ca, sa, _ = canonical_team(str(ev.away_team), known_teams)
        home_c = ch if sh == "alias" else str(ev.home_team)
        away_c = ca if sa == "alias" else str(ev.away_team)
        if home_c == row["home"] and away_c == row["away"]:
            for side, pcol in (("h", "pH"), ("d", "pD"), ("a", "pA")):
                med = float(getattr(ev, f"odds_median_{side}"))
                best = float(getattr(ev, f"odds_best_{side}"))
                row[f"odds_median_{side}"] = med
                row[f"odds_best_{side}"] = best
                row[f"edge_median_{side}"] = float(row[pcol]) * med - 1.0
                row[f"edge_best_{side}"] = float(row[pcol]) * best - 1.0
            inv = {s: 1.0 / float(getattr(ev, f"odds_median_{s}")) for s in ("h", "d", "a")}
            tot = sum(inv.values())
            row["oddsapi_pH"], row["oddsapi_pD"], row["oddsapi_pA"] = inv["h"] / tot, inv["d"] / tot, inv["a"] / tot
            row["odds_n_bookmakers"] = int(ev.n_bookmakers)
            row["odds_matched"] = True
            return row
    row["odds_matched"] = False
    return row
