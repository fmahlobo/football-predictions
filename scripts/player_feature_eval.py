"""Walk-forward gate for the v4 player-strength feature set.

Runs the exact adopted pipeline twice (feature_set v2 vs v4) over the same
window/leagues and compares pooled adopted-model metrics. Predeclared
adoption rule: v4 pooled 1X2 log-loss improves by >= 0.0015 AND accuracy
is not worse by more than 0.002. Anything else -> keep v2 (feature code
stays available behind feature_set='v4').

Usage: uv run python scripts/player_feature_eval.py [--leagues E0,SP1]
       [--from-season 2122]
Outputs land in clean-data/phase5/player-eval-{v2,v4} so they persist
(unlike /tmp, which was cleaned and lost the 2026-12-15 gate outputs);
production clean-data outputs are not touched. Requires
cached/downloaded soccer-data for the window.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from football_predictions.config import DEFAULT_LEAGUES
from football_predictions.metrics import compute_metrics
from football_predictions.models import ModelConfig
from football_predictions.pipeline import run_backtest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "clean-data" / "phase5"
ADOPT_LOGLOSS_GAIN = 0.0015
MAX_ACC_DROP = 0.002


def pooled_metrics(feature_set: str, leagues: list[str], from_season: str) -> dict:
    clean_dir = BASE / f"player-eval-{feature_set}"
    preds_path = clean_dir / "predictions.csv"
    if preds_path.exists() and preds_path.stat().st_size > 0:
        print(f"reusing saved predictions in {clean_dir}")
        import pandas as pd

        predictions = pd.read_csv(preds_path, low_memory=False)
    else:
        if clean_dir.exists():
            shutil.rmtree(clean_dir)
        cfg = ModelConfig(calibration="sigmoid", feature_set=feature_set,
                          blend="none", poisson_half_life_days=730.0)
        result = run_backtest(leagues=leagues, from_season=from_season, data_root=ROOT / "soccer-data",
                              clean_dir=clean_dir, model_cfg=cfg, download_if_missing=False, fresh=True)
        predictions = result["predictions"]
    metrics = compute_metrics(predictions)
    adopted = metrics[(metrics["model"] == "gbm") & (metrics["market"] == "1X2")]

    def value(league: str, metric: str) -> float:
        row = adopted[(adopted["league"] == league) & (adopted["metric"] == metric)]
        return float(row.iloc[0]["value"]) if len(row) else float("nan")

    per_league = {str(lg): (value(lg, "log_loss"), value(lg, "accuracy"))
                  for lg in sorted(set(adopted["league"]) - {"ALL"})}
    return {"n": int(adopted[adopted["league"] == "ALL"].iloc[0]["n"]),
            "logloss": value("ALL", "log_loss"), "accuracy": value("ALL", "accuracy"),
            "per_league": per_league}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leagues", default=",".join(DEFAULT_LEAGUES))
    ap.add_argument("--from-season", default="2122")
    args = ap.parse_args()
    leagues = [s.strip() for s in args.leagues.split(",") if s.strip()]

    print("=== v2 (adopted) ===")
    v2 = pooled_metrics("v2", leagues, args.from_season)
    print("=== v4 (player strength) ===")
    v4 = pooled_metrics("v4", leagues, args.from_season)

    print(f"\n{'league':<8} {'v2 logloss':>11} {'v4 logloss':>11} {'diff':>8}  v2 acc -> v4 acc")
    for lg in leagues:
        if lg in v2["per_league"] and lg in v4["per_league"]:
            l2, a2 = v2["per_league"][lg]
            l4, a4 = v4["per_league"][lg]
            print(f"{lg:<8} {l2:>11.4f} {l4:>11.4f} {l4 - l2:>+8.4f}  {a2:.4f} -> {a4:.4f}")
    print(f"\nPOOLED n={v2['n']}  logloss {v2['logloss']:.4f} -> {v4['logloss']:.4f} "
          f"(diff {v4['logloss'] - v2['logloss']:+.4f})")
    print(f"accuracy {v2['accuracy']:.4f} -> {v4['accuracy']:.4f} "
          f"(diff {v4['accuracy'] - v2['accuracy']:+.4f})")

    gain = v2["logloss"] - v4["logloss"]
    acc_drop = v2["accuracy"] - v4["accuracy"]
    adopt = gain >= ADOPT_LOGLOSS_GAIN and acc_drop <= MAX_ACC_DROP
    print(f"\nGATE: logloss gain {gain:+.4f} (need >= {ADOPT_LOGLOSS_GAIN}), "
          f"accuracy drop {acc_drop:+.4f} (allowed <= {MAX_ACC_DROP})")
    print("VERDICT:", "ADOPT v4" if adopt else "KEEP v2 (v4 not adopted)")


if __name__ == "__main__":
    main()
