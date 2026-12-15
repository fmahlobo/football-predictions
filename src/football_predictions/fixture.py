"""Predicting a single unplayed fixture from trained state (legacy §7, fixed).

Fixes vs legacy:
- away team's form GF reads its away rows (legacy passed the columns swapped)
- H2H counted from each team's perspective
- a fixture in a new season starts season points at 0 and Elo regressed
- form/season points are recomputed from actual match history; the legacy
  builder read the last row's *pre-match* form columns, which exclude each
  team's most recent match (off by one)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURES_V3, OU_LINES_EXTENDED, season_code_for_date, season_start_year
from .features import FeatureConfig
from .fixture_ingestion import canonical_team
from .models import ModelBundle, _predict_rows


def _team_history(features: pd.DataFrame, team: str, before: pd.Timestamp | None = None) -> pd.DataFrame:
    """Matches involving `team` (optionally strictly before `before`), points/GF/GA per perspective."""
    sub = features[(features["homeTeam"] == team) | (features["awayTeam"] == team)]
    if before is not None:
        sub = sub[sub["date"] < before]
    sub = sub.sort_values("date")
    rows = []
    for r in sub.itertuples():
        at_home = r.homeTeam == team
        gf = r.fullTimeHomeGoals if at_home else r.fullTimeAwayGoals
        ga = r.fullTimeAwayGoals if at_home else r.fullTimeHomeGoals
        if r.fullTimeResult == "D":
            pts = 1.0
        elif (r.fullTimeResult == "H" and at_home) or (r.fullTimeResult == "A" and not at_home):
            pts = 3.0
        else:
            pts = 0.0
        rowd = r._asdict()
        sotf = rowd.get("homeShotsOnTarget") if at_home else rowd.get("awayShotsOnTarget")
        sota = rowd.get("awayShotsOnTarget") if at_home else rowd.get("homeShotsOnTarget")
        corf = rowd.get("homeCorners") if at_home else rowd.get("awayCorners")
        cora = rowd.get("awayCorners") if at_home else rowd.get("homeCorners")
        shotf = rowd.get("homeShots") if at_home else rowd.get("awayShots")
        rows.append({"date": r.date, "season": str(r.season), "points": pts, "gf": float(gf), "ga": float(ga),
                     "sotf": float(sotf) if sotf is not None and pd.notna(sotf) else np.nan,
                     "sota": float(sota) if sota is not None and pd.notna(sota) else np.nan,
                     "corf": float(corf) if corf is not None and pd.notna(corf) else np.nan,
                     "cora": float(cora) if cora is not None and pd.notna(cora) else np.nan,
                     "shotf": float(shotf) if shotf is not None and pd.notna(shotf) else np.nan})
    return pd.DataFrame(rows)


def _form_means(history: pd.DataFrame, n: int = 5) -> tuple[float, ...]:
    if len(history) == 0:
        return (float("nan"),) * 7
    tail = history.tail(n)
    return (float(tail["points"].mean()), float(tail["gf"].mean()),
            float(tail["sotf"].mean()), float(tail["sota"].mean()),
            float(tail["corf"].mean()), float(tail["cora"].mean()), float(tail["shotf"].mean()))


def _last_date(features: pd.DataFrame, team: str):
    sub = features[(features["homeTeam"] == team) | (features["awayTeam"] == team)]
    return sub["date"].max() if len(sub) else None


def build_fixture_features(home_team, away_team, match_date, features: pd.DataFrame,
                           ratings: dict[str, float], cfg: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
    match_date = pd.Timestamp(match_date)
    fixture_season = season_code_for_date(match_date.date())
    fixture_year = season_start_year(fixture_season)
    # As-of view: only matches strictly before the fixture date may contribute
    # form/points/H2H/rest (review fix — previously all history leaked in).
    asof = features[features["date"] < match_date] if len(features) else features
    last_year = max((season_start_year(str(s)) for s in asof["season"].unique()), default=fixture_year)
    new_season = fixture_year > last_year

    def regressed(team: str) -> float:
        r = ratings.get(team, cfg.elo_start)
        if new_season:
            r = cfg.elo_start + (r - cfg.elo_start) * cfg.elo_season_regression
        return float(r)

    home_elo, away_elo = regressed(home_team), regressed(away_team)

    home_hist = _team_history(asof, home_team)
    away_hist = _team_history(asof, away_team)
    (home_form_pts, home_form_gf, home_form_sot, home_form_sota,
     home_form_cor, home_form_cora, home_form_shot) = _form_means(home_hist, cfg.form_n)
    (away_form_pts, away_form_gf, away_form_sot, away_form_sota,
     away_form_cor, away_form_cora, away_form_shot) = _form_means(away_hist, cfg.form_n)

    def season_pts(hist: pd.DataFrame) -> float:
        if new_season or len(hist) == 0:
            return 0.0
        return float(hist.loc[hist["season"] == fixture_season, "points"].sum())

    pair = asof[
        ((asof["homeTeam"].isin([home_team, away_team])) & (asof["awayTeam"].isin([home_team, away_team])))
    ]
    # Oriented H2H: wins credited to the team that won, whichever venue.
    home_wins = away_wins = draws = 0
    for r in pair.itertuples():
        if r.fullTimeResult == "D":
            draws += 1
        elif (r.fullTimeResult == "H" and r.homeTeam == home_team) or (r.fullTimeResult == "A" and r.awayTeam == home_team):
            home_wins += 1
        else:
            away_wins += 1

    hd = home_hist["date"].max() if len(home_hist) and "date" in home_hist.columns else _last_date(asof, home_team)
    ad = away_hist["date"].max() if len(away_hist) and "date" in away_hist.columns else _last_date(asof, away_team)
    # Uncapped, matching the training-feature computation (features.py).
    home_rest = max((match_date - hd).days, 0) if hd is not None and pd.notna(hd) else np.nan
    away_rest = max((match_date - ad).days, 0) if ad is not None and pd.notna(ad) else np.nan

    row = {
        "homeTeam": home_team, "awayTeam": away_team, "ah_line": np.nan,
        "homeElo": home_elo, "awayElo": away_elo, "eloDiff": home_elo - away_elo,
        # Recomputed from each team's full recent history (home and away combined).
        "homeFormPoints": home_form_pts,
        "awayFormPoints": away_form_pts,
        "homeFormGF": home_form_gf,
        "awayFormGF": away_form_gf,
        "homeFormSOT": home_form_sot,
        "awayFormSOT": away_form_sot,
        "homeFormSOTA": home_form_sota,
        "awayFormSOTA": away_form_sota,
        "homeFormCorners": home_form_cor,
        "awayFormCorners": away_form_cor,
        "homeFormCornersA": home_form_cora,
        "awayFormCornersA": away_form_cora,
        "homeFormShots": home_form_shot,
        "awayFormShots": away_form_shot,
        "homeSeasonPoints": season_pts(home_hist),
        "awaySeasonPoints": season_pts(away_hist),
        "homeRestDays": home_rest, "awayRestDays": away_rest,
        "h2hCount": int(home_wins + away_wins + draws),
        "homeWins_h2h": int(home_wins), "awayWins_h2h": int(away_wins), "draws_h2h": int(draws),
        "homePlayerStrength": float((cfg.player_strength or {}).get((fixture_season, home_team), 0.0)),
        "awayPlayerStrength": float((cfg.player_strength or {}).get((fixture_season, away_team), 0.0)),
    }
    row["pointsDiff"] = row["homeSeasonPoints"] - row["awaySeasonPoints"]
    row["playerStrengthDiff"] = row["homePlayerStrength"] - row["awayPlayerStrength"]
    return pd.DataFrame([row])[["homeTeam", "awayTeam", "ah_line"] + FEATURES_V3
                                + ["homePlayerStrength", "awayPlayerStrength", "playerStrengthDiff"]]


def predict_fixture(bundle: ModelBundle, home_team, away_team, match_date,
                    features: pd.DataFrame, ratings: dict[str, float],
                    cfg: FeatureConfig = FeatureConfig()) -> dict:
    # Canonicalise names exactly as the batch path does (review fix): the
    # single-fixture entry point previously fed long-form names straight to
    # the model, silently falling back to default ratings.
    notes: list[str] = []
    known = {str(t) for t in set(features["homeTeam"]) | set(features["awayTeam"])} if len(features) else set()
    canonical = {}
    for side, value in (("home", home_team), ("away", away_team)):
        canon, status, suggestion = canonical_team(str(value), known) if known else (str(value), "exact", None)
        if status == "alias" and canon != value:
            notes.append(f"{side} team {value!r} aliased to {canon!r}")
        elif status == "unknown":
            hint = f" (did you mean {suggestion!r}?)" if suggestion else ""
            notes.append(f"WARNING unknown {side} team {value!r}{hint} — using default rating/history")
        canonical[side] = canon
    home_team, away_team = canonical["home"], canonical["away"]
    if len(features) and pd.Timestamp(match_date) <= features["date"].max():
        notes.append("fixture date is not after the last training match; form/history are "
                     "as-of filtered, but Elo/Poisson parameters are end-of-training")
    X = build_fixture_features(home_team, away_team, match_date, features, ratings, cfg)
    pred = _predict_rows(bundle, X, X)[0]
    out = {
        "date": pd.Timestamp(match_date), "home": home_team, "away": away_team,
        "pH": pred["pH"], "pD": pred["pD"], "pA": pred["pA"],
        "pred_1x2": pred["pred_1x2"], "p_btts": pred["p_btts"], "pred_btts": pred["pred_btts"],
        "tg_reg": pred["tg_reg"], "tg_poisson": pred["tg_poisson"],
        "exp_total_goals": pred.get("exp_total_goals"),
        "most_likely_total": pred.get("most_likely_total"),
        "p_most_likely_total": pred.get("p_most_likely_total"),
        "exp_goals_home": pred.get("exp_goals_home"), "exp_goals_away": pred.get("exp_goals_away"),
        "top_score_1": pred.get("top_score_1"), "p_top_score_1": pred.get("p_top_score_1"),
        "dc_1x": pred.get("dc_1x"), "dc_12": pred.get("dc_12"), "dc_x2": pred.get("dc_x2"),
    }
    for line in OU_LINES_EXTENDED:
        p_o = pred.get(f"p_over{line}_pois")
        out[f"p_over{line}"] = p_o
        out[f"pred_over{line}"] = f"Over {line}" if (p_o is not None and p_o > 0.5) else f"Under {line}"
    if "corners_reg" in pred:
        out["corners_reg"] = pred["corners_reg"]
        out["exp_corners_total"] = pred.get("exp_corners_total")
        out["most_likely_corners"] = pred.get("most_likely_corners")
        out["p_most_likely_corners"] = pred.get("p_most_likely_corners")
        for line in (8.5, 9.5, 10.5, 11.5):
            out[f"p_over{line}_corners"] = pred.get(f"p_over{line}_corners")
    if notes:
        out["warnings"] = notes
    return out
