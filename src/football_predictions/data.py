"""Loading and normalising football-data.co.uk files.

Odds columns are kept (renamed clearly) rather than dropped as in the legacy
script: they serve as the bookmaker benchmark and for edge/value columns.
Season is taken from the file stem (the download manifest), not a regex.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import LEAGUES, season_label

RENAME = {
    "Div": "div", "Date": "date", "Time": "time",
    "HomeTeam": "homeTeam", "AwayTeam": "awayTeam",
    "FTHG": "fullTimeHomeGoals", "FTAG": "fullTimeAwayGoals", "FTR": "fullTimeResult",
    "HTHG": "halfTimeHomeGoals", "HTAG": "halfTimeAwayGoals", "HTR": "halfTimeResult",
    "Referee": "referee", "HS": "homeShots", "AS": "awayShots",
    "HST": "homeShotsOnTarget", "AST": "awayShotsOnTarget",
    "HF": "homeFouls", "AF": "awayFouls", "HC": "homeCorners", "AC": "awayCorners",
    "HY": "homeYellowCards", "AY": "awayYellowCards",
    "HR": "homeRedCards", "AR": "awayRedCards",
}

# Selected odds columns (opening + closing), renamed to a stable grammar.
ODDS_RENAME: dict[str, str] = {}


def _odds(prefix_src: str, prefix_dst: str) -> None:
    for suf, out in (("H", "h"), ("D", "d"), ("A", "a")):
        ODDS_RENAME[f"{prefix_src}{suf}"] = f"{prefix_dst}_{out}"


for _src, _dst in [
    ("B365", "odds_b365"), ("Avg", "odds_avg"), ("Max", "odds_max"),
    ("B365C", "odds_b365_close"), ("AvgC", "odds_avg_close"), ("MaxC", "odds_max_close"),
]:
    _odds(_src, _dst)

ODDS_RENAME.update({
    "B365>2.5": "odds_b365_over25", "B365<2.5": "odds_b365_under25",
    "Avg>2.5": "odds_avg_over25", "Avg<2.5": "odds_avg_under25",
    "Max>2.5": "odds_max_over25", "Max<2.5": "odds_max_under25",
    "B365C>2.5": "odds_b365_close_over25", "B365C<2.5": "odds_b365_close_under25",
    "AvgC>2.5": "odds_avg_close_over25", "AvgC<2.5": "odds_avg_close_under25",
    "MaxC>2.5": "odds_max_close_over25", "MaxC<2.5": "odds_max_close_under25",
    "AHh": "ah_line", "AHCh": "ah_line_close",
    "B365AHH": "odds_b365_ah_h", "B365AHA": "odds_b365_ah_a",
    "AvgAHH": "odds_avg_ah_h", "AvgAHA": "odds_avg_ah_a",
    "B365CAHH": "odds_b365_close_ah_h", "B365CAHA": "odds_b365_close_ah_a",
    "AvgCAHH": "odds_avg_close_ah_h", "AvgCAHA": "odds_avg_close_ah_a",
})

KEEP = list(RENAME.values()) + list(ODDS_RENAME.values())


def parse_dates(values: pd.Series) -> pd.Series:
    """football-data uses dd/mm/yy (older) and dd/mm/yyyy (newer)."""
    return pd.to_datetime(values, format="mixed", dayfirst=True, errors="coerce")


def _strip_team_names(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("homeTeam", "awayTeam", "referee"):
        if col in df.columns:
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def load_season_file(path: Path, div: str) -> pd.DataFrame:
    season = path.stem  # e.g. '2425' — from the manifest location, not file contents
    try:
        # encoding_errors: some league files (e.g. SC0) contain stray latin-1 bytes.
        df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig", encoding_errors="ignore")
    except (UnicodeDecodeError, TypeError, ValueError):
        df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    df = df.rename(columns={**RENAME, **ODDS_RENAME})
    keep = [c for c in KEEP if c in df.columns]
    df = df[keep].copy()
    df["league"] = div
    df["leagueName"] = LEAGUES.get(div, div)
    df["season"] = season
    df["seasonLabel"] = season_label(season) if season.isdigit() and len(season) == 4 else season
    df["sourceFile"] = path.name
    df["date"] = parse_dates(df["date"])
    # Some leagues/seasons use '#' placeholders for missing odds — coerce to NaN.
    for c in df.columns:
        if c.startswith("odds_") or c in ("ah_line", "ah_line_close"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return _strip_team_names(df)


def load_league(div: str, root: Path = Path("soccer-data")) -> pd.DataFrame:
    files = sorted((root / div).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSVs for league {div} under {root / div} — run `download` first")
    frames = [load_season_file(f, div) for f in files]
    data = pd.concat(frames, ignore_index=True, sort=False)
    return data.sort_values("date", kind="stable").reset_index(drop=True)


def split_played_fixtures(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Drop blank padding rows (current-season files have trailing empty lines).
    data = data[data["date"].notna() & data["homeTeam"].notna() & data["awayTeam"].notna()].copy()
    played_mask = (
        data["fullTimeResult"].isin(["H", "D", "A"])
        & data["fullTimeHomeGoals"].notna()
        & data["fullTimeAwayGoals"].notna()
    )
    played = data[played_mask].copy()
    fixtures = data[~played_mask].copy()
    # De-duplicate identical fixtures (same league/date/teams), keep first.
    played = played.drop_duplicates(subset=["league", "date", "homeTeam", "awayTeam"], keep="first")
    return played.reset_index(drop=True), fixtures.reset_index(drop=True)
