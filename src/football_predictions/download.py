"""Download season CSVs from football-data.co.uk (personal/research use)."""

from __future__ import annotations

import time
import urllib.request
from datetime import date
from pathlib import Path

from .config import BASE_URL, season_code_for_date, season_codes

USER_AGENT = "football-predictions/0.1 (personal research; https://www.football-data.co.uk/)"


def season_url(div: str, season: str) -> str:
    return BASE_URL.format(season=season, div=div)


def _valid_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 200:
        return False
    with path.open(encoding="utf-8", errors="ignore") as fh:
        header = fh.readline()
    return "HomeTeam" in header and "FTHG" in header


def download_season(div: str, season: str, root: Path, force: bool = False, retries: int = 4) -> Path:
    dest = root / div / f"{season}.csv"
    if not force and _valid_csv(dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(season_url(div, season), headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(".tmp")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                out.write(resp.read())
            if not _valid_csv(tmp):
                tmp.unlink(missing_ok=True)
                raise ValueError(f"downloaded file for {div} {season} failed validation")
            tmp.replace(dest)
            return dest
        except Exception as exc:  # transient DNS/network errors are common; retry with backoff
            last_exc = exc
            tmp.unlink(missing_ok=True)
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"download failed for {div} {season} after {retries} attempts: {last_exc}") from last_exc


NEW_LEAGUE_URL = "https://www.football-data.co.uk/new/{code}.csv"


def _valid_new_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 200:
        return False
    with path.open(encoding="utf-8", errors="ignore") as fh:
        header = fh.readline()
    return "Home" in header and "HG" in header


def download_new_league(code: str, root: Path, force: bool = False, max_age_days: int | None = 7,
                        retries: int = 3) -> Path:
    """Download a football-data 'new leagues' single-file dataset (all seasons in one CSV).

    Stored as soccer-data/<CODE>/current.csv with columns
    Country,League,Season,Date,Time,Home,Away,HG,AG,... (see hybrid loader).
    Skipped when the local copy is valid and younger than max_age_days (None = always skip if valid).
    """
    import time as _time

    dest = root / code / "current.csv"
    if not force and _valid_new_csv(dest):
        if max_age_days is None:
            return dest
        age_days = (_time.time() - dest.stat().st_mtime) / 86400.0
        if age_days < max_age_days:
            return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = NEW_LEAGUE_URL.format(code=code)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(".tmp")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                out.write(resp.read())
            if not _valid_new_csv(tmp):
                tmp.unlink(missing_ok=True)
                raise ValueError(f"downloaded new-league file for {code} failed validation")
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                _time.sleep(2 ** attempt)
    raise RuntimeError(f"download failed for new league {code}: {last_exc}") from last_exc


def refresh_current_season(divs: list[str], root: Path, today: date | None = None) -> dict[str, Path]:
    """Force re-download of the current season's file per league.

    download_all/download skips files that merely exist and look valid, so
    local copies never pick up newly played results (current-season files
    are downloaded with future fixtures blank). Settling predictions
    against actuals needs the scores refreshed explicitly. Failures are
    reported, not fatal (stale file remains in place).
    """
    season = season_code_for_date(today or date.today())
    out: dict[str, Path] = {}
    for div in divs:
        try:
            out[div] = download_season(div, season, Path(root), force=True)
            print(f"  refreshed {div} {season}")
        except Exception as exc:
            print(f"  ! refresh {div} {season} failed: {exc}")
    return out


def download_all(
    leagues: list[str],
    from_season: str,
    to_season: str | None = None,
    root: Path = Path("soccer-data"),
    force: bool = False,
) -> dict[str, list[Path]]:
    """Download every league/season; returns {div: [paths]}. Failures are reported, not fatal."""
    downloaded: dict[str, list[Path]] = {}
    for div in leagues:
        paths: list[Path] = []
        for season in season_codes(from_season, to_season):
            try:
                paths.append(download_season(div, season, root, force=force))
            except Exception as exc:  # keep going: one bad season shouldn't kill the run
                print(f"  ! {div} {season}: {exc}")
        downloaded[div] = paths
        print(f"{div}: {len(paths)} season files in {root / div}")
    return downloaded
