"""Download season CSVs from football-data.co.uk (personal/research use)."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

from .config import BASE_URL, season_codes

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
