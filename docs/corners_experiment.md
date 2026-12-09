# Corners experiment (FEATURES_V3) — result: NOT adopted

Run: walk-forward backtest, sigmoid calibration, no blend, Poisson HL730,
feature set v3 (v2 + rolling corners-for/against and shots-for form).
Outputs: `clean-data/phase5/corners_v3/`. Baseline: expanding league-mean
total corners (strictly pre-match), Poisson probabilities from that mean.

## Corners: regressor vs league-mean baseline

| League | n | MAE reg | MAE base | LL@10.5 reg | LL@10.5 base |
|---|---|---|---|---|---|
| B1 | 1815 | 2.815 | 2.690 | 0.7198 | 0.6830 |
| D1 | 2042 | 2.831 | 2.680 | 0.7031 | 0.6670 |
| E0 | 2540 | 2.791 | 2.754 | 0.7067 | 0.6901 |
| E1 | 3702 | 2.763 | 2.731 | 0.6965 | 0.6850 |
| F1 | 2367 | 2.733 | 2.627 | 0.6715 | 0.6455 |
| I1 | 2540 | 2.855 | 2.824 | 0.6836 | 0.6691 |
| N1 | 2019 | 2.892 | 2.749 | 0.7278 | 0.6880 |
| P1 | 2014 | 2.894 | 2.791 | 0.7041 | 0.6740 |
| SP1 | 2546 | 2.684 | 2.682 | 0.6579 | 0.6516 |

Pooled MAE regressor **2.800** vs baseline **2.726** (+0.073, worse in every
league). O/U log-loss worse on every line: 8.5 +0.018, 9.5 +0.021,
10.5 +0.022, 11.5 +0.022. Match-level corner totals are mean-reverting
noise at current feature depth; the GBM overfits.

Coverage note: `totalCorners` is missing for early seasons in B1 (966
matches), N1 (1224) and P1 (1158) in the source files — training/eval rows
for corners exclude those (fit uses dropna; analysis n=21,585 of 21,592).

## Goal markets under v3 (cost of the extra features)

| Metric | v3 experiment | sigmoid-v2 reference |
|---|---|---|
| 1X2 GBM log-loss | 1.0248 | 1.0262 |
| 1X2 accuracy | 0.4916 | 0.4899 |
| BTTS GBM log-loss | 0.6899 | 0.6896 |
| Total-goals MAE (regressor) | 1.3441 | 1.3442 |

Negligible differences — v3 features neither help nor hurt goals
materially, but with no corners gain there is nothing to adopt.

## Decision

**Not adopted.** Defaults remain feature set v2 (no corner model in
saved bundles). The v3 feature set, corner regressor, metrics rows and
persisted-state columns remain in code behind `--feature-set v3` for
future experiments (e.g. per-team corner Poisson/NB rates or pace
features), and old saved models remain loadable (corner fields are
`getattr`-guarded; missing V3 columns median-impute).
