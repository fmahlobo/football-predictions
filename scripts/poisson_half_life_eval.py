"""Phase 5 Exp 4: recency-weighted Poisson vs unweighted baseline.

Same walk-forward folds as the main backtest (start 50%, step 500).
Baseline (unweighted) numbers are taken from the Phase 3 predictions file;
weighted variants refit Poisson per fold and score 1X2/BTTS/O-U2.5 from
the score matrix. Writes clean-data/phase5/poisson_half_life.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from football_predictions.config import DEFAULT_LEAGUES
from football_predictions.features import FeatureConfig
from football_predictions.markets import score_matrix_markets
from football_predictions.pipeline import _league_features
from football_predictions.poisson import fit_poisson

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-15


def eval_poisson(features: pd.DataFrame, half_life_days, start_frac=0.5, step=500):
    n = len(features)
    rows = []
    i = int(n * start_frac)
    while i < n:
        train, test = features.iloc[:i], features.iloc[i:min(i + step, n)]
        model = fit_poisson(train, half_life_days=half_life_days)
        for r in test.itertuples():
            if r.homeTeam not in model.params or r.awayTeam not in model.params:
                continue
            d = score_matrix_markets(model.score_matrix(r.homeTeam, r.awayTeam))
            rows.append({
                "y": {"H": 0, "D": 1, "A": 2}[r.fullTimeResult],
                "p1": d["pH_pois"], "p2": d["pD_pois"], "p3": d["pA_pois"],
                "pb": d["p_btts_pois"], "btts": int(r.btts),
                "po25": d["p_over2.5_pois"], "over25": int(r.totalGoals > 2.5),
            })
        i += step
    df = pd.DataFrame(rows)
    p = np.clip(df[["p1", "p2", "p3"]].to_numpy(), EPS, 1)
    p /= p.sum(axis=1, keepdims=True)
    return {
        "n": len(df),
        "1X2_logloss": float(log_loss(df["y"], p, labels=[0, 1, 2])),
        "BTTS_logloss": float(log_loss(df["btts"], np.clip(df["pb"], EPS, 1 - EPS), labels=[0, 1])),
        "OU25_logloss": float(log_loss(df["over25"], np.clip(df["po25"], EPS, 1 - EPS), labels=[0, 1])),
    }


def main():
    baseline = pd.read_csv(ROOT / "clean-data/predictions.csv")
    out = []
    for div in DEFAULT_LEAGUES:
        _, _, features, _ = _league_features(div, ROOT / "soccer-data", FeatureConfig())
        sub = baseline[baseline["league"] == div]
        y = sub["y_1x2"].astype(int).to_numpy()
        p = np.clip(sub[["pH_pois", "pD_pois", "pA_pois"]].to_numpy(), EPS, 1)
        p /= p.sum(axis=1, keepdims=True)
        out.append({"league": div, "half_life_days": "none", "1X2_logloss": float(log_loss(y, p, labels=[0, 1, 2])),
                    "BTTS_logloss": float(log_loss(sub["btts"], np.clip(sub["p_btts_pois"], EPS, 1 - EPS), labels=[0, 1])),
                    "OU25_logloss": float(log_loss((sub["totalGoals"] > 2.5).astype(int),
                                                   np.clip(sub["p_over2.5_pois"], EPS, 1 - EPS), labels=[0, 1])),
                    "n": len(sub)})
        for hl in (730, 1460):
            res = eval_poisson(features, hl)
            out.append({"league": div, "half_life_days": hl, **res})
            print(div, hl, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}, flush=True)
    df = pd.DataFrame(out)
    pooled = df.groupby("half_life_days").apply(
        lambda g: pd.Series({
            "1X2_logloss": float(np.average(g["1X2_logloss"], weights=g["n"])),
            "BTTS_logloss": float(np.average(g["BTTS_logloss"], weights=g["n"])),
            "OU25_logloss": float(np.average(g["OU25_logloss"], weights=g["n"])),
            "n": int(g["n"].sum()),
        }), include_groups=False).reset_index()
    pooled.insert(0, "league", "ALL")
    result = pd.concat([df, pooled], ignore_index=True)
    dest = ROOT / "clean-data/phase5/poisson_half_life.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest, index=False)
    print("\nPOOLED (n-weighted):")
    print(pooled.round(4).to_string(index=False))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
