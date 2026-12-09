"""Assemble clean-data/phase5/comparison.md from all experiment outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "clean-data/phase5"

CONFIGS = [
    ("Exp 1a calibration=none", P5 / "cal_none"),
    ("Exp 1b calibration=sigmoid", P5 / "cal_sigmoid"),
    ("Exp 2 sigmoid+blend(inner,1X2+BTTS)", P5 / "blend_inner"),
    ("Exp 3 sigmoid+shots v2", P5 / "shots_v2"),
    ("Exp 4b per-league Elo tuned (no blend)", P5 / "elo_tuned"),
    ("Exp 5 stacking OOF lambdas (no blend)", P5 / "stacking"),
    ("Adopted (sigmoid+v2+blend1X2+Poisson HL730)", P5 / "adopted"),
]


def rps(y: np.ndarray, p: np.ndarray) -> float:
    onehot = np.eye(3)[y]
    return float((((p.cumsum(1) - onehot.cumsum(1)) ** 2).sum(1)).mean())


def pooled_metrics(folder: Path) -> dict:
    m = pd.read_csv(folder / "metrics.csv")
    s = m[m["league"] == "ALL"].set_index(["market", "model", "metric"])["value"]

    def g(market, model, metric):
        try:
            return float(s.loc[(market, model, metric)])
        except KeyError:
            return float("nan")

    preds = pd.read_csv(folder / "predictions.csv", usecols=["y_1x2", "pH", "pD", "pA"])
    p = np.clip(preds[["pH", "pD", "pA"]].to_numpy(), 1e-15, 1)
    p = p / p.sum(1, keepdims=True)
    return {
        "1X2 GBM logloss": g("1X2", "gbm", "log_loss"),
        "1X2 GBM RPS": rps(preds["y_1x2"].astype(int).to_numpy(), p),
        "1X2 GBM acc": g("1X2", "gbm", "accuracy"),
        "1X2 Poisson logloss": g("1X2", "poisson", "log_loss"),
        "BTTS GBM logloss": g("BTTS", "gbm", "log_loss"),
        "BTTS GBM acc": g("BTTS", "gbm", "accuracy"),
        "O/U2.5 Poisson logloss": g("O/U 2.5", "poisson_matrix", "log_loss"),
        "TG MAE regressor": g("total_goals", "regressor", "mae"),
        "TG MAE Poisson": g("total_goals", "poisson", "mae"),
        "Correct-score top1": g("correct_score", "poisson_top1", "hit_rate"),
        # Older experiment folders predate the market_avg_mixed rename.
        "Market 1X2 logloss (benchmark)": next(
            (v for v in (g("1X2", "market_avg_mixed", "log_loss"), g("1X2", "market_avg_close", "log_loss"))
             if v == v), float("nan")),
    }


def snapshot_row() -> dict:
    """Phase 3 baseline row from the preserved snapshot (root clean-data/
    was overwritten by the adopted-config overnight fresh run, so its
    metrics.csv is no longer the Phase 3 baseline)."""
    snap = pd.read_csv(P5 / "baseline_phase3_snapshot.csv")
    pooled = snap[snap["league"] == "ALL"].set_index(["market", "model", "metric"])["value"]

    def g(market, model, metric):
        try:
            return float(pooled.loc[(market, model, metric)])
        except KeyError:
            return float("nan")

    return {
        "1X2 GBM logloss": g("1X2", "gbm", "log_loss"),
        "1X2 GBM RPS": g("1X2", "gbm", "rps"),
        "1X2 GBM acc": g("1X2", "gbm", "accuracy"),
        "1X2 Poisson logloss": g("1X2", "poisson", "log_loss"),
        "BTTS GBM logloss": g("BTTS", "gbm", "log_loss"),
        "BTTS GBM acc": g("BTTS", "gbm", "accuracy"),
        "O/U2.5 Poisson logloss": g("O/U 2.5", "poisson_matrix", "log_loss"),
        "TG MAE regressor": g("total_goals", "regressor", "mae"),
        "TG MAE Poisson": g("total_goals", "poisson", "mae"),
        "Correct-score top1": g("correct_score", "poisson_top1", "hit_rate"),
        "Market 1X2 logloss (benchmark)": next(
            (v for v in (g("1X2", "market_avg_mixed", "log_loss"), g("1X2", "market_avg_close", "log_loss"))
             if v == v), float("nan")),
    }


def main():
    rows = []
    if (P5 / "baseline_phase3_snapshot.csv").exists():
        rows.append({"config": "Phase 3 baseline (isotonic, v1) — snapshot", **snapshot_row()})
    for label, folder in CONFIGS:
        if not (folder / "metrics.csv").exists():
            print(f"skip {label} (no metrics at {folder})")
            continue
        rows.append({"config": label, **pooled_metrics(folder)})
    df = pd.DataFrame(rows).set_index("config")
    lines = [
        "# Phase 5 comparison (pooled, all leagues, walk-forward)",
        "",
        "Primary metric: log-loss (lower better); RPS for 1X2 (lower better); accuracy secondary.",
        "Odds are benchmark-only in every config. Market row = overround-normalised bookmaker implied probabilities (closing average where available, else opening/Bet365). Phase 3 row is from baseline_phase3_snapshot.csv (root files overwritten by the adopted-config overnight fresh run).",
        "",
        "| config | " + " | ".join(df.columns) + " |",
        "|" + "---|" * (len(df.columns) + 1),
    ]
    for label, row in df.iterrows():
        lines.append("| " + label + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")

    hl_path = P5 / "poisson_half_life.csv"
    if hl_path.exists():
        hl = pd.read_csv(hl_path)
        pooled = hl[hl["league"] == "ALL"]
        lines += ["", "## Exp 4 — Poisson recency weighting (same-subset fair baseline 1X2 logloss = 1.0192, n≈20,273)"]
        for _, r in pooled.iterrows():
            lines.append(f"- half-life {r['half_life_days']}: 1X2 {r['1X2_logloss']:.4f} · BTTS {r['BTTS_logloss']:.4f} · O/U2.5 {r['OU25_logloss']:.4f}")

    # Per-league 1X2 GBM logloss: baseline vs adopted
    def per_league(folder):
        m = pd.read_csv(folder / "metrics.csv")
        s = m[(m["market"] == "1X2") & (m["model"] == "gbm") & (m["metric"] == "log_loss") & (m["league"] != "ALL")]
        return s.set_index("league")["value"]

    snap = pd.read_csv(P5 / "baseline_phase3_snapshot.csv")
    base = snap[(snap["market"] == "1X2") & (snap["model"] == "gbm") & (snap["metric"] == "log_loss")
                & (snap["league"] != "ALL")].set_index("league")["value"]
    adop = per_league(P5 / "adopted")
    lines += ["", "## Per-league 1X2 GBM log-loss: Phase 3 baseline → adopted", ""]
    lines.append("| league | baseline | adopted | diff |")
    lines.append("|---|---|---|---|")
    for lg in base.index:
        lines.append(f"| {lg} | {base[lg]:.4f} | {adop[lg]:.4f} | {adop[lg] - base[lg]:+.4f} |")

    lines += [
        "",
        "## Adoption decisions",
        "- **Calibration sigmoid**: adopted — beat none/isotonic pooled and in all 9 leagues (Exp 1).",
        "- **Blend (inner weights)**: adopted for 1X2 only (Ex 2: pooled −0.019, 8/9 leagues); BTTS blending rejected (pooled worsened).",
        "- **Shots features v2**: adopted — small pooled gain but improved 1X2 in all 9 leagues and TG regressor MAE (Exp 3).",
        "- **Poisson half-life 730d**: adopted — fair-subset pooled 1X2 1.0192 → 1.0059, 8/9 leagues (Exp 4).",
        "- **Stacking (stretch)**: tested with nested out-of-fold λ generation — pooled 1X2 logloss unchanged (1.0262 vs 1.0262); NOT adopted.",
        "- **Per-league Elo tuning**: inner-validation grid per league (scripts/elo_tuning.py), verified walk-forward — pooled −0.0016, below the 0.005 gate; NOT adopted (flag/file retained).",
        "- **Reliability diagnostics**: built (scripts/reliability_report.py; reliability_bins.csv written by finalize). Adopted ECE beats Phase 3 in nearly every market/class.",
        "",
    ]
    out = P5 / "comparison.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(df.round(4).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
