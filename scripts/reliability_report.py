"""Reliability (calibration) report from stored walk-forward predictions.

Usage: python scripts/reliability_report.py [label=predictions.csv ...]
Defaults to adopted experiment vs root overnight-fresh predictions (both
adopted config). NOTE: root clean-data/predictions.csv was overwritten by
the overnight fresh backtest, so a Phase 3 comparison is no longer
regenerable from disk — see clean-data/phase5/baseline_phase3_snapshot.md
for the preserved Phase 3 ECE record. Writes
clean-data/phase5/reliability_report.md and reliability_bins.csv.
ECE = sum over bins of (n_bin/N) * |obs_freq - mean_pred| (lower is better).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from football_predictions.metrics import reliability_table

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "clean-data/phase5"

DEFAULTS = {
    "adopted_phase5": P5 / "adopted/predictions.csv",
    "root_overnight_fresh": ROOT / "clean-data/predictions.csv",
}


def ece_table(bins: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for keys, g in bins.groupby(["league", "market", "model", "class_label"]):
        n = g["n"].sum()
        if n == 0:
            continue
        ece = float((g["n"] / n * (g["obs_freq"] - g["mean_pred"]).abs()).sum())
        rows.append({"config": label, "league": keys[0], "market": keys[1], "model": keys[2],
                     "class_label": keys[3], "n": int(n), "ece": round(ece, 4)})
    return pd.DataFrame(rows)


def render(all_bins: pd.DataFrame, ece: pd.DataFrame) -> str:
    lines = ["# Reliability diagnostics (walk-forward predictions)", "",
             "ECE by fixed-width probability bins (0.1 width). Lower is better; 0 = perfectly calibrated.",
             "1X2 rows are per-class binary calibration; `1X2_top_label` compares argmax confidence to hit rate.", ""]
    topline = ece[(ece["league"] == "ALL")]
    piv = topline.pivot_table(index=["market", "model", "class_label"], columns="config", values="ece", aggfunc="first")
    lines.append("## Pooled ECE (ALL leagues)")
    lines.append("")
    lines.append("| market | model | class | " + " | ".join(piv.columns) + " |")
    lines.append("|---|---|---|" + "---|" * len(piv.columns))
    for (mkt, model, lab), row in piv.iterrows():
        lines.append(f"| {mkt} | {model} | {lab} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines.append("")
    # Top-label bins detail for ALL, per config
    for cfg in piv.columns:
        sub = all_bins[(all_bins["config"] == cfg) & (all_bins["league"] == "ALL") & (all_bins["market"] == "1X2_top_label")]
        if sub.empty:
            continue
        lines.append(f"## 1X2 top-label bins — {cfg} (GBM)")
        g = sub[sub["model"] == "gbm"]
        lines.append("| bin | n | mean conf | hit rate |")
        lines.append("|---|---|---|---|")
        for r in g.itertuples():
            lines.append(f"| {r.bin_lo:.1f}–{r.bin_hi:.1f} | {r.n} | {r.mean_pred:.3f} | {r.obs_freq:.3f} |")
        lines.append("")
    lines.append("_Bins with n=0 omitted. See reliability_bins.csv for per-league detail._")
    lines.append("")
    return "\n".join(lines)


def main():
    specs = {}
    for arg in sys.argv[1:]:
        if "=" in arg:
            label, path = arg.split("=", 1)
            specs[label] = Path(path)
    if not specs:
        specs = DEFAULTS
    all_bins, all_ece = [], []
    for label, path in specs.items():
        preds = pd.read_csv(path, low_memory=False)
        bins = reliability_table(preds)
        bins.insert(0, "config", label)
        ece = ece_table(bins, label)
        all_bins.append(bins)
        all_ece.append(ece)
        print(label, "bins", len(bins), "preds", len(preds))
    bins_all = pd.concat(all_bins, ignore_index=True)
    ece_all = pd.concat(all_ece, ignore_index=True)
    bins_all.to_csv(P5 / "reliability_bins.csv", index=False)
    ece_all.to_csv(P5 / "reliability_ece.csv", index=False)
    (P5 / "reliability_report.md").write_text(render(bins_all, ece_all), encoding="utf-8")
    print(ece_all[ece_all["league"] == "ALL"].round(4).to_string(index=False))
    print(f"\nwrote {P5}/reliability_report.md + reliability_bins.csv + reliability_ece.csv")


if __name__ == "__main__":
    main()
