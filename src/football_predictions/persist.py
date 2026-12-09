"""Per-league trained-model persistence (joblib), stamped with trained-through date."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

STATE_COLUMNS = [
    "date", "season", "homeTeam", "awayTeam",
    "fullTimeHomeGoals", "fullTimeAwayGoals", "fullTimeResult",
    "homeShotsOnTarget", "awayShotsOnTarget",
    "homeCorners", "awayCorners", "homeShots", "awayShots",
]


@dataclass
class SavedLeagueModel:
    league: str
    bundle: object
    ratings: dict[str, float]
    trained_through: str  # ISO date of last played match in training data
    features_state: pd.DataFrame  # trimmed history needed to build fixture features
    feature_cfg: object = field(repr=False, default=None)


def _trim_state(features: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in STATE_COLUMNS if c in features.columns]
    return features[cols].copy()


def save_league_model(path: Path, league: str, bundle, ratings: dict[str, float],
                      features: pd.DataFrame, feature_cfg) -> SavedLeagueModel:
    last = features["date"].max()
    saved = SavedLeagueModel(
        league=league, bundle=bundle, ratings=dict(ratings),
        trained_through=str(last.date()) if hasattr(last, "date") else str(last),
        features_state=_trim_state(features), feature_cfg=feature_cfg,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(saved, fh, protocol=4)
    tmp.replace(path)
    return saved


def load_league_model(path: Path) -> SavedLeagueModel:
    with path.open("rb") as fh:
        return pickle.load(fh)  # noqa: S301 - own trained models only


def model_path(models_dir: Path, league: str) -> Path:
    return models_dir / f"{league}.joblib"
