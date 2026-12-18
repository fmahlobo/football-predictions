"""Configuration: league codes, feature list, markets, season helpers."""

from __future__ import annotations

from datetime import date

# football-data.co.uk division code -> league name ("odds & results" tables).
LEAGUES: dict[str, str] = {
    "E0": "Premier League",
    "E1": "Championship",
    "E2": "League One",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
    "N1": "Eredivisie",
    "B1": "Pro League",
    "P1": "Primeira Liga",
}
DEFAULT_LEAGUES = list(LEAGUES)
DEFAULT_FROM_SEASON = "1314"  # 2013/14: complete stats + multiple bookmakers

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"

# Pre-match features (same 16 as the legacy script).
FEATURES = [
    "homeElo", "awayElo", "eloDiff",
    "homeFormPoints", "awayFormPoints", "homeFormGF", "awayFormGF",
    "homeSeasonPoints", "awaySeasonPoints", "pointsDiff",
    "homeRestDays", "awayRestDays",
    "h2hCount", "homeWins_h2h", "awayWins_h2h", "draws_h2h",
]

# Phase-5 v2 feature set: v1 + rolling shots-on-target for/against (data already in files).
FEATURES_V2 = FEATURES + [
    "homeFormSOT", "awayFormSOT", "homeFormSOTA", "awayFormSOTA",
]

# Phase-5 corners experiment: v2 + rolling corners/shots form (FEATURES_V3).
FEATURES_V3 = FEATURES_V2 + [
    "homeFormCorners", "awayFormCorners", "homeFormCornersA", "awayFormCornersA",
    "homeFormShots", "awayFormShots",
]

# Player-strength experiment: v2 + prior-season SofaScore player-rating
# strength per team (see player_data.py). NOT adopted by default — the
# walk-forward gate (scripts/player_feature_eval.py) decides. Diff-only
# encoding (2026-12-17 diagnosis: absolute home/away columns were collinear
# noise next to Elo; the diff is the actual signal).
FEATURES_V4 = FEATURES_V2 + [
    "playerStrengthDiff",
]

# Tier-1 set: v2 + recency-weighted form, venue-split form, shot-quality
# (SOT/shots), fixture congestion, season points-per-game. ADOPTED default
# 2026-12-18 — gate-passed vs v2 (log-loss 1.0314 -> 1.0288, acc +0.0024;
# see clean-data/phase5/gate-v5-verdict.json).
FEATURES_V5 = FEATURES_V2 + [
    "homeRecencyPoints", "awayRecencyPoints", "homeRecencyGF", "awayRecencyGF",
    "homeRecencySOT", "awayRecencySOT", "homeRecencySOTA", "awayRecencySOTA",
    "homeFormSOTShotsRatio", "awayFormSOTShotsRatio", "sotShotsDiff",
    "homeVenuePoints", "awayVenuePoints", "homeVenueGF", "awayVenueGF",
    "homeCongestion14", "awayCongestion14", "congestionDiff",
    "homeSeasonPPG", "awaySeasonPPG", "seasonPPGDiff",
]

# Margin-of-victory Elo experiment: same v2 columns, Elo updates scaled by
# goal difference (FeatureConfig.mov_k=True). Shares FEATURES_V2 columns.
FEATURES_V6 = FEATURES_V2

FEATURE_SETS = {"v1": FEATURES, "v2": FEATURES_V2, "v3": FEATURES_V3, "v4": FEATURES_V4,
                "v5": FEATURES_V5, "v6": FEATURES_V6}

CORNERS_LINES = [8.5, 9.5, 10.5, 11.5]

OU_LINES_EXTENDED = [0.5, 1.5, 2.5, 3.5, 4.5]


def season_start_year(code: str) -> int:
    """'2425' -> 2024, '9394' -> 1993, '0001' -> 2000."""
    start2 = int(code[:2])
    return 1900 + start2 if start2 >= 70 else 2000 + start2


def season_label(code: str) -> str:
    start = season_start_year(code)
    return f"{start}/{(start + 1) % 100:02d}"


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_codes(from_code: str, to_code: str | None = None) -> list[str]:
    start = season_start_year(from_code)
    end = season_start_year(to_code) if to_code else current_season_start_year()
    return [season_code(y) for y in range(start, end + 1)]


def current_season_start_year(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def season_code_for_date(d: date) -> str:
    start = d.year if d.month >= 7 else d.year - 1
    return season_code(start)
