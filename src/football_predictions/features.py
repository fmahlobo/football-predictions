"""Sequential, strictly pre-match feature engineering for one league.

Implemented as a single chronological pass (team histories kept in dicts)
rather than the legacy merge-based transforms. Fixes vs legacy:
- H2H counted from each team's perspective (not the venue of past meetings)
- form/season-points/rest computed from explicit history — no leakage
  (the current match is appended to histories only after its row is built)
- Elo regresses toward the mean between seasons (parameterised)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    elo_k: float = 20.0
    elo_home_adv: float = 65.0
    elo_start: float = 1500.0
    elo_season_regression: float = 0.75  # fraction of (rating - start) kept over a season break
    form_n: int = 5
    recency_half_life: float = 2.0  # matches; exponential weights for v5 recency form
    mov_k: bool = False  # margin-of-victory Elo multiplier (v6 experiment)
    # Optional {(season_code, canonical_team): prior-season player strength}
    # (centered SofaScore rating, see player_data.py). None -> all zeros.
    player_strength: dict | None = None


def _mov_multiplier(goal_diff: int) -> float:
    """FiveThirtyEight-style MOV multiplier on goal difference (win=1)."""
    ad = abs(int(goal_diff))
    if ad <= 1:
        return 1.0
    if ad == 2:
        return 1.5
    return min(1.5 + (ad - 2) * 0.2, 2.4)


def _expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def build_features(df: pd.DataFrame, cfg: FeatureConfig = FeatureConfig()) -> tuple[pd.DataFrame, dict[str, float]]:
    """df: played matches of ONE league with parsed dates. Returns (features, final Elo ratings)."""
    df = df.sort_values("date", kind="stable").reset_index(drop=True)

    ratings: dict[str, float] = {}
    history: dict[str, list[tuple[float, float, float]]] = {}  # team -> [(points, gf, ga, sotf, sota, corf, cora, shotf), ...]
    season_points: dict[tuple[str, str], float] = {}
    season_matches: dict[tuple[str, str], int] = {}
    home_history: dict[str, list[tuple[float, float]]] = {}  # team -> [(points, gf), ...] at home
    away_history: dict[str, list[tuple[float, float]]] = {}
    match_dates: dict[str, list[pd.Timestamp]] = {}  # for congestion counts
    last_date: dict[str, pd.Timestamp] = {}
    h2h_wins: dict[tuple[str, str], dict[str, int]] = {}
    h2h_draws: dict[tuple[str, str], int] = {}

    cols: dict[str, list] = {name: [] for name in [
        "homeElo", "awayElo", "homeEloPost", "awayEloPost",
        "homeFormPoints", "awayFormPoints", "homeFormGF", "awayFormGF", "homeFormGA", "awayFormGA",
        "homeFormSOT", "awayFormSOT", "homeFormSOTA", "awayFormSOTA",
        "homeFormCorners", "awayFormCorners", "homeFormCornersA", "awayFormCornersA",
        "homeFormShots", "awayFormShots",
        "homeSeasonPoints", "awaySeasonPoints", "homeRestDays", "awayRestDays",
        "h2hCount", "homeWins_h2h", "awayWins_h2h", "draws_h2h",
        "homePlayerStrength", "awayPlayerStrength",
        "homeRecencyPoints", "awayRecencyPoints", "homeRecencyGF", "awayRecencyGF",
        "homeRecencySOT", "awayRecencySOT", "homeRecencySOTA", "awayRecencySOTA",
        "homeFormSOTShotsRatio", "awayFormSOTShotsRatio",
        "homeVenuePoints", "awayVenuePoints", "homeVenueGF", "awayVenueGF",
        "homeCongestion14", "awayCongestion14",
        "homeSeasonPPG", "awaySeasonPPG",
    ]}
    current_season: str | None = None

    for row in df.itertuples():
        season = str(row.season)
        if current_season is not None and season != current_season and cfg.elo_season_regression < 1.0:
            r = cfg.elo_season_regression
            ratings = {t: cfg.elo_start + (v - cfg.elo_start) * r for t, v in ratings.items()}
        current_season = season

        home, away = row.homeTeam, row.awayTeam
        rh = ratings.get(home, cfg.elo_start)
        ra = ratings.get(away, cfg.elo_start)

        def form(team: str) -> tuple[float, ...]:
            hist = history.get(team, [])[-cfg.form_n:]
            if not hist:
                return (np.nan,) * 8
            arr = np.asarray(hist, dtype=float)
            return tuple(float(x) for x in np.nanmean(arr, axis=0))  # type: ignore[return-value]

        h_fp, h_fgf, h_fga, h_fsot, h_fsota, h_fcor, h_fcora, h_fshot = form(home)
        a_fp, a_fgf, a_fga, a_fsot, a_fsota, a_fcor, a_fcora, a_fshot = form(away)
        pair = tuple(sorted((home, away)))
        wins = h2h_wins.get(pair, {})
        cols["homeElo"].append(rh); cols["awayElo"].append(ra)
        cols["homeFormPoints"].append(h_fp); cols["awayFormPoints"].append(a_fp)
        cols["homeFormGF"].append(h_fgf); cols["awayFormGF"].append(a_fgf)
        cols["homeFormGA"].append(h_fga); cols["awayFormGA"].append(a_fga)
        cols["homeFormSOT"].append(h_fsot); cols["awayFormSOT"].append(a_fsot)
        cols["homeFormSOTA"].append(h_fsota); cols["awayFormSOTA"].append(a_fsota)
        cols["homeFormCorners"].append(h_fcor); cols["awayFormCorners"].append(a_fcor)
        cols["homeFormCornersA"].append(h_fcora); cols["awayFormCornersA"].append(a_fcora)
        cols["homeFormShots"].append(h_fshot); cols["awayFormShots"].append(a_fshot)
        cols["homeSeasonPoints"].append(season_points.get((season, home), 0.0))
        cols["awaySeasonPoints"].append(season_points.get((season, away), 0.0))
        cols["homeRestDays"].append((row.date - last_date[home]).days if home in last_date else np.nan)
        cols["awayRestDays"].append((row.date - last_date[away]).days if away in last_date else np.nan)
        cols["h2hCount"].append(int(sum(wins.values()) + h2h_draws.get(pair, 0)))
        cols["homeWins_h2h"].append(int(wins.get(home, 0)))  # current home team's wins, any venue
        cols["awayWins_h2h"].append(int(wins.get(away, 0)))
        cols["draws_h2h"].append(int(h2h_draws.get(pair, 0)))

        # --- Tier-1 v5/v6 features (pre-match, from history state only) ---
        def recency(team: str):
            hist = history.get(team, [])[-10:]
            if not hist:
                return (np.nan,) * 4
            arr = np.asarray(hist, dtype=float)
            w = 0.5 ** ((len(hist) - 1 - np.arange(len(hist))) / cfg.recency_half_life)
            out = []
            for j in (0, 1, 3, 4):  # points, gf, sotf, sota
                col = arr[:, j]
                ok = ~np.isnan(col)
                out.append(float(np.average(col[ok], weights=w[ok])) if ok.any() else np.nan)
            return tuple(out)

        h_rp, h_rgf, h_rsot, h_rsota = recency(home)
        a_rp, a_rgf, a_rsot, a_rsota = recency(away)
        cols["homeRecencyPoints"].append(h_rp); cols["awayRecencyPoints"].append(a_rp)
        cols["homeRecencyGF"].append(h_rgf); cols["awayRecencyGF"].append(a_rgf)
        cols["homeRecencySOT"].append(h_rsot); cols["awayRecencySOT"].append(a_rsot)
        cols["homeRecencySOTA"].append(h_rsota); cols["awayRecencySOTA"].append(a_rsota)
        cols["homeFormSOTShotsRatio"].append((h_fsot / h_fshot) if h_fshot and not np.isnan(h_fshot) and h_fshot > 0 else np.nan)
        cols["awayFormSOTShotsRatio"].append((a_fsot / a_fshot) if a_fshot and not np.isnan(a_fshot) and a_fshot > 0 else np.nan)

        def venue(team: str, at_home: bool):
            hist = (home_history if at_home else away_history).get(team, [])[-5:]
            if not hist:
                return (np.nan, np.nan)
            arr = np.asarray(hist, dtype=float)
            return (float(np.nanmean(arr[:, 0])), float(np.nanmean(arr[:, 1])))

        h_vp, h_vgf = venue(home, True)
        a_vp, a_vgf = venue(away, False)
        cols["homeVenuePoints"].append(h_vp); cols["awayVenuePoints"].append(a_vp)
        cols["homeVenueGF"].append(h_vgf); cols["awayVenueGF"].append(a_vgf)

        def congestion(team: str) -> float:
            dates = [d for d in match_dates.get(team, []) if (row.date - d).days <= 14]
            return float(len(dates))

        cols["homeCongestion14"].append(congestion(home))
        cols["awayCongestion14"].append(congestion(away))

        def season_ppg(team: str) -> float:
            m = season_matches.get((season, team), 0)
            return (season_points.get((season, team), 0.0) / m) if m > 0 else np.nan

        cols["homeSeasonPPG"].append(season_ppg(home))
        cols["awaySeasonPPG"].append(season_ppg(away))
        # Prior-season player strength only (keyed by season): no leakage
        # from the current season's player data. Missing -> league mean (0).
        _ps = cfg.player_strength or {}
        cols["homePlayerStrength"].append(float(_ps.get((season, home), 0.0)))
        cols["awayPlayerStrength"].append(float(_ps.get((season, away), 0.0)))

        # --- update state with this match (after the row is built) ---
        eh = _expected(rh + cfg.elo_home_adv, ra)
        if row.fullTimeResult == "H":
            sh, hp, ap = 1.0, 3.0, 0.0
        elif row.fullTimeResult == "D":
            sh, hp, ap = 0.5, 1.0, 1.0
        else:
            sh, hp, ap = 0.0, 0.0, 3.0
        k_eff = cfg.elo_k * (_mov_multiplier(int(row.fullTimeHomeGoals) - int(row.fullTimeAwayGoals)) if cfg.mov_k else 1.0)
        ratings[home] = rh + k_eff * (sh - eh)
        ratings[away] = ra + k_eff * ((1.0 - sh) - (1.0 - eh))
        cols["homeEloPost"].append(ratings[home]); cols["awayEloPost"].append(ratings[away])

        rowd = row._asdict()

        def _f(col):
            v = rowd.get(col)
            return float(v) if v is not None and pd.notna(v) else np.nan

        h_sot, a_sot = _f("homeShotsOnTarget"), _f("awayShotsOnTarget")
        h_cor, a_cor = _f("homeCorners"), _f("awayCorners")
        h_shot, a_shot = _f("homeShots"), _f("awayShots")
        history.setdefault(home, []).append(
            (hp, float(row.fullTimeHomeGoals), float(row.fullTimeAwayGoals), h_sot, a_sot, h_cor, a_cor, h_shot))
        history.setdefault(away, []).append(
            (ap, float(row.fullTimeAwayGoals), float(row.fullTimeHomeGoals), a_sot, h_sot, a_cor, h_cor, a_shot))
        home_history.setdefault(home, []).append((hp, float(row.fullTimeHomeGoals)))
        away_history.setdefault(away, []).append((ap, float(row.fullTimeAwayGoals)))
        season_points[(season, home)] = season_points.get((season, home), 0.0) + hp
        season_points[(season, away)] = season_points.get((season, away), 0.0) + ap
        season_matches[(season, home)] = season_matches.get((season, home), 0) + 1
        season_matches[(season, away)] = season_matches.get((season, away), 0) + 1
        match_dates.setdefault(home, []).append(row.date)
        match_dates.setdefault(away, []).append(row.date)
        last_date[home] = row.date; last_date[away] = row.date
        if row.fullTimeResult == "D":
            h2h_draws[pair] = h2h_draws.get(pair, 0) + 1
        else:
            winner = home if row.fullTimeResult == "H" else away
            h2h_wins.setdefault(pair, {})[winner] = h2h_wins.get(pair, {}).get(winner, 0) + 1

    out = df.copy()
    for name, values in cols.items():
        out[name] = values
    out["eloDiff"] = out["homeElo"] - out["awayElo"]
    out["pointsDiff"] = out["homeSeasonPoints"] - out["awaySeasonPoints"]
    out["playerStrengthDiff"] = out["homePlayerStrength"] - out["awayPlayerStrength"]
    out["sotShotsDiff"] = out["homeFormSOTShotsRatio"] - out["awayFormSOTShotsRatio"]
    out["congestionDiff"] = out["homeCongestion14"] - out["awayCongestion14"]
    out["seasonPPGDiff"] = out["homeSeasonPPG"] - out["awaySeasonPPG"]
    out["btts"] = ((out["fullTimeHomeGoals"] > 0) & (out["fullTimeAwayGoals"] > 0)).astype(int)
    out["totalGoals"] = out["fullTimeHomeGoals"] + out["fullTimeAwayGoals"]
    if "homeCorners" in out.columns and "awayCorners" in out.columns:
        out["totalCorners"] = out["homeCorners"] + out["awayCorners"]
    else:
        out["homeCorners"] = np.nan
        out["awayCorners"] = np.nan
        out["totalCorners"] = np.nan
    out["y_1x2"] = out["fullTimeResult"].map({"H": 0, "D": 1, "A": 2})
    return out, ratings
