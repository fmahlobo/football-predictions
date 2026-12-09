"""Per-league Elo tuning on an inner temporal validation split.

For each league: train on the first 70% of dates (with an 80/20 fit/calibration
split inside it, sigmoid calibration as in the adopted config), validate 1X2
log-loss on the last 30%. Grid: K x home_advantage x season_regression.
Writes clean-data/phase5/elo_tuning.csv with selected=1 on the best combo
per league. NOTE: selection uses this validation split only — the chosen
params are then verified (or not) by the full walk-forward experiment run.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from football_predictions import data as data_mod
from football_predictions.config import DEFAULT_LEAGUES
from football_predictions.features import FeatureConfig, build_features
from football_predictions.models import ModelConfig, _calibrate, make_classifier

ROOT = Path(__file__).resolve().parents[1]
GRID_K = [10.0, 20.0, 30.0]
GRID_HOME = [50.0, 65.0, 80.0]
GRID_REG = [0.5, 0.75, 1.0]
CFG = ModelConfig(calibration="sigmoid", feature_set="v2", blend="none", poisson_half_life_days=730.0)


def evaluate(features: pd.DataFrame) -> tuple[float, float, int]:
    cut70 = features["date"].quantile(0.70)
    train = features[features["date"] <= cut70]
    val = features[features["date"] > cut70]
    cut80 = train["date"].quantile(0.8)
    fit_df, cal_df = train[train["date"] <= cut80], train[train["date"] > cut80]
    feats = CFG.features
    medians = fit_df[feats].median()
    X_fit, X_cal, X_val = (fit_df[feats].fillna(medians), cal_df[feats].fillna(medians),
                           val[feats].fillna(medians))
    base = make_classifier(CFG).fit(X_fit, fit_df["y_1x2"].astype(int))
    clf = _calibrate(base, X_cal, cal_df["y_1x2"].astype(int), "sigmoid")
    p = clf.predict_proba(X_val)
    aligned = np.zeros((len(val), 3))
    for j, c in enumerate(clf.classes_):
        aligned[:, int(c)] = p[:, j]
    y = val["y_1x2"].astype(int).to_numpy()
    ll = float(log_loss(y, np.clip(aligned, 1e-15, 1), labels=[0, 1, 2]))
    acc = float(accuracy_score(y, aligned.argmax(1)))
    return ll, acc, len(val)


def main():
    rows = []
    for div in DEFAULT_LEAGUES:
        played, _ = data_mod.split_played_fixtures(data_mod.load_league(div, ROOT / "soccer-data"))
        for k, home, reg in itertools.product(GRID_K, GRID_HOME, GRID_REG):
            fcfg = FeatureConfig(elo_k=k, elo_home_adv=home, elo_season_regression=reg)
            feats, _ = build_features(played, fcfg)
            ll, acc, n = evaluate(feats)
            rows.append({"league": div, "elo_k": k, "elo_home_adv": home,
                         "elo_season_regression": reg, "val_logloss": ll,
                         "val_accuracy": acc, "n_val": n,
                         "is_default": int(k == 20.0 and home == 65.0 and reg == 0.75)})
            print(div, k, home, reg, round(ll, 4), flush=True)
    df = pd.DataFrame(rows)
    best_idx = df.groupby("league")["val_logloss"].idxmin()
    df["selected"] = 0
    df.loc[best_idx, "selected"] = 1
    dest = ROOT / "clean-data/phase5/elo_tuning.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    print("\nSelected vs default (validation logloss):")
    for div, g in df.groupby("league"):
        sel = g[g["selected"] == 1].iloc[0]
        dflt = g[g["is_default"] == 1].iloc[0]
        print(f"{div}: selected K={sel.elo_k} home={sel.elo_home_adv} reg={sel.elo_season_regression} "
              f"ll={sel.val_logloss:.4f} | default ll={dflt.val_logloss:.4f} | diff={sel.val_logloss - dflt.val_logloss:+.4f}")
    pooled_sel = float(np.average(df[df["selected"] == 1]["val_logloss"], weights=df[df["selected"] == 1]["n_val"]))
    pooled_dflt = float(np.average(df[df["is_default"] == 1]["val_logloss"], weights=df[df["is_default"] == 1]["n_val"]))
    print(f"\nPooled selected {pooled_sel:.4f} vs default {pooled_dflt:.4f} (diff {pooled_sel - pooled_dflt:+.4f})")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
