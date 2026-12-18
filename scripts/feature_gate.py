"""Generalised walk-forward feature gate (extracted from player_feature_eval).

Runs the adopted pipeline for a candidate feature set / feature config over
the same window and compares pooled GBM 1X2 metrics against the saved v2
baseline (or a fresh v2 run). Predeclared adoption rule (unchanged):
log-loss gain >= 0.0015 AND accuracy drop <= 0.002.

Outputs land in clean-data/phase5/gate-<name>/ so they persist.
Production clean-data outputs are never touched.

Usage: uv run python scripts/feature_gate.py --set v5 [--mov-k]
       uv run python scripts/feature_gate.py --set v6 --mov-k --elo-k 20
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from football_predictions.config import DEFAULT_LEAGUES
from football_predictions.features import FeatureConfig
from football_predictions.metrics import compute_metrics
from football_predictions.models import ModelConfig
from football_predictions.pipeline import run_backtest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "clean-data" / "phase5"
ADOPT_LOGLOSS_GAIN = 0.0015
MAX_ACC_DROP = 0.002


def pooled_metrics(feature_set: str, leagues: list[str], from_season: str,
                   feat_cfg: FeatureConfig | None = None, name: str | None = None) -> dict:
    tag = name or feature_set
    clean_dir = BASE / f"gate-{tag}"
    preds_path = clean_dir / "predictions.csv"
    # Reuse only for the plain baseline (fixed config); experiments always fresh.
    if preds_path.exists() and preds_path.stat().st_size > 0 and feat_cfg is None and feature_set == "v2":
        print(f"reusing saved predictions in {clean_dir}")
        import pandas as pd

        predictions = pd.read_csv(preds_path, low_memory=False)
    else:
        if clean_dir.exists():
            shutil.rmtree(clean_dir)
        cfg = ModelConfig(calibration="sigmoid", feature_set=feature_set,
                          blend="none", poisson_half_life_days=730.0)
        result = run_backtest(leagues=leagues, from_season=from_season, data_root=ROOT / "soccer-data",
                              clean_dir=clean_dir, model_cfg=cfg,
                              feature_cfg=feat_cfg or FeatureConfig(),
                              download_if_missing=False, fresh=True)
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
    ap.add_argument("--set", required=True, dest="feature_set")
    ap.add_argument("--mov-k", action="store_true", help="MOV-scaled Elo updates")
    ap.add_argument("--elo-k", type=float, default=20.0)
    ap.add_argument("--leagues", default=",".join(DEFAULT_LEAGUES))
    ap.add_argument("--from-season", default="2122")
    ap.add_argument("--baseline", default="v2")
    args = ap.parse_args()
    leagues = [s.strip() for s in args.leagues.split(",") if s.strip()]
    name = args.feature_set + ("-mov" if args.mov_k else "")
    feat_cfg = FeatureConfig(elo_k=args.elo_k, mov_k=args.mov_k)

    print(f"=== baseline {args.baseline} ===")
    base = pooled_metrics(args.baseline, leagues, args.from_season)
    print(f"=== candidate {name} ===")
    cand = pooled_metrics(args.feature_set, leagues, args.from_season,
                          feat_cfg=feat_cfg, name=name)

    print(f"\n{'league':<8} {'base ll':>9} {'cand ll':>9} {'diff':>8}  base acc -> cand acc")
    for lg in leagues:
        if lg in base["per_league"] and lg in cand["per_league"]:
            l2, a2 = base["per_league"][lg]
            l4, a4 = cand["per_league"][lg]
            print(f"{lg:<8} {l2:>9.4f} {l4:>9.4f} {l4 - l2:>+8.4f}  {a2:.4f} -> {a4:.4f}")
    print(f"\nPOOLED n={base['n']}  logloss {base['logloss']:.4f} -> {cand['logloss']:.4f} "
          f"(diff {cand['logloss'] - base['logloss']:+.4f})")
    print(f"accuracy {base['accuracy']:.4f} -> {cand['accuracy']:.4f} "
          f"(diff {cand['accuracy'] - base['accuracy']:+.4f})")

    gain = base["logloss"] - cand["logloss"]
    acc_drop = base["accuracy"] - cand["accuracy"]
    adopt = gain >= ADOPT_LOGLOSS_GAIN and acc_drop <= MAX_ACC_DROP
    print(f"\nGATE: logloss gain {gain:+.4f} (need >= {ADOPT_LOGLOSS_GAIN}), "
          f"accuracy drop {acc_drop:+.4f} (allowed <= {MAX_ACC_DROP})")
    print("VERDICT:", f"ADOPT {name}" if adopt else f"KEEP {args.baseline} ({name} not adopted)")
    (BASE / f"gate-{name}-verdict.json").write_text(json.dumps(
        {"baseline": base, "candidate": cand, "gain": gain, "acc_drop": acc_drop,
         "adopt": adopt}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
