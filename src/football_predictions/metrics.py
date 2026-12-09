"""Walk-forward evaluation: model vs bookmaker benchmark, per market."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error, mean_squared_error

from .poisson import poisson_over_prob

EPS = 1e-15


def _safe_logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return float(log_loss(y, p, labels=[0, 1]) if p.ndim == 1 else log_loss(y, p, labels=[0, 1, 2]))


def _add(rows: list[dict], league: str, market: str, model: str, metric: str, value: float, n: int) -> None:
    rows.append({"league": league, "market": market, "model": model,
                 "metric": metric, "value": float(value), "n": int(n)})


def _value_roi(df: pd.DataFrame, odds_prefix: str, pcols: dict[str, str], threshold: float = 0.05):
    """Flat-stake bets where p*odds-1 > threshold, per 1X2 selection."""
    actual = df["fullTimeResult"].to_numpy()
    bets = profit = 0
    hits = 0
    for label, pcol in pcols.items():
        odds_col = f"{odds_prefix}_{'h' if label == 'H' else 'd' if label == 'D' else 'a'}"
        if odds_col not in df.columns or pcol not in df.columns:
            continue
        p = df[pcol].to_numpy(dtype=float)
        odds = df[odds_col].to_numpy(dtype=float)
        edge = p * odds - 1.0
        mask = np.isfinite(edge) & (edge > threshold)
        if not mask.any():
            continue
        won = actual[mask] == label
        bets += int(mask.sum())
        hits += int(won.sum())
        profit += float(((odds[mask] - 1.0) * won - 1.0 * (~won)).sum())
    if bets == 0:
        return 0, float("nan"), float("nan"), float("nan")
    return bets, hits / bets, profit, profit / bets


def compute_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for league, df in list(preds.groupby("league")) + [("ALL", preds)]:
        df = df.reset_index(drop=True)
        n = len(df)
        if n == 0:
            continue
        name = league
        y1 = df["y_1x2"].astype(int).to_numpy()
        for model, cols in [("gbm", ["pH", "pD", "pA"]), ("poisson", ["pH_pois", "pD_pois", "pA_pois"]),
                            ("market_avg_mixed", ["mkt_pH", "mkt_pD", "mkt_pA"])]:
            if not all(c in df.columns for c in cols):
                continue
            sub = df.dropna(subset=cols)
            if len(sub) == 0:
                continue
            p = sub[cols].to_numpy(dtype=float)
            p = np.clip(p, EPS, 1)
            p = p / p.sum(axis=1, keepdims=True)
            yy = sub["y_1x2"].astype(int).to_numpy()
            _add(rows, name, "1X2", model, "accuracy", accuracy_score(yy, p.argmax(axis=1)), len(sub))
            _add(rows, name, "1X2", model, "log_loss", _safe_logloss(yy, p), len(sub))
            onehot = np.eye(3)[yy]
            _add(rows, name, "1X2", model, "brier_multiclass", float(((p - onehot) ** 2).sum(axis=1).mean()), len(sub))
            rps = float((((p.cumsum(1) - onehot.cumsum(1)) ** 2).sum(1)).mean())
            _add(rows, name, "1X2", model, "rps", rps, len(sub))

        yb = df["btts"].astype(int).to_numpy()
        for model, col in [("gbm", "p_btts"), ("poisson", "p_btts_pois")]:
            if col not in df.columns:
                continue
            sub = df.dropna(subset=[col])
            p = np.clip(sub[col].to_numpy(dtype=float), EPS, 1 - EPS)
            yy = sub["btts"].astype(int).to_numpy()
            _add(rows, name, "BTTS", model, "accuracy", accuracy_score(yy, (p > 0.5).astype(int)), len(sub))
            _add(rows, name, "BTTS", model, "log_loss", _safe_logloss(yy, p), len(sub))
            _add(rows, name, "BTTS", model, "brier", brier_score_loss(yy, p), len(sub))

        yt = df["totalGoals"].to_numpy(dtype=float)
        for model, col in [("regressor", "tg_reg"), ("poisson", "tg_poisson")]:
            if col not in df.columns:
                continue
            pred = df[col].to_numpy(dtype=float)
            _add(rows, name, "total_goals", model, "mae", mean_absolute_error(yt, pred), n)
            _add(rows, name, "total_goals", model, "rmse", float(np.sqrt(mean_squared_error(yt, pred))), n)

        for line in (0.5, 1.5, 2.5, 3.5, 4.5):
            y_over = (yt > line).astype(int)
            for model, col in [("poisson_matrix", f"p_over{line}_pois")]:
                if col not in df.columns:
                    continue
                sub = df.dropna(subset=[col])
                p = np.clip(sub[col].to_numpy(dtype=float), EPS, 1 - EPS)
                yy = (sub["totalGoals"].to_numpy(dtype=float) > line).astype(int)
                _add(rows, name, f"O/U {line}", model, "accuracy", accuracy_score(yy, (p > 0.5).astype(int)), len(sub))
                _add(rows, name, f"O/U {line}", model, "log_loss", _safe_logloss(yy, p), len(sub))
                _add(rows, name, f"O/U {line}", model, "brier", brier_score_loss(yy, p), len(sub))
            if float(line).is_integer() is False and line in (1.5, 2.5, 3.5) and "tg_reg" in df.columns:
                p = np.clip(np.array([poisson_over_prob(x, line) for x in df["tg_reg"]]), EPS, 1 - EPS)
                yy = y_over
                _add(rows, name, f"O/U {line}", "regressor_poisson_cdf", "log_loss", _safe_logloss(yy, p), n)
                _add(rows, name, f"O/U {line}", "regressor_poisson_cdf", "brier", brier_score_loss(yy, p), n)

        if "mkt_p_over25" in df.columns:
            sub = df.dropna(subset=["mkt_p_over25"])
            if len(sub):
                p = np.clip(sub["mkt_p_over25"].to_numpy(dtype=float), EPS, 1 - EPS)
                yy = (sub["totalGoals"].to_numpy(dtype=float) > 2.5).astype(int)
                _add(rows, name, "O/U 2.5", "market", "log_loss", _safe_logloss(yy, p), len(sub))

        if "top_score_1" in df.columns:
            actual_score = (df["fullTimeHomeGoals"].astype(int).astype(str) + "-"
                            + df["fullTimeAwayGoals"].astype(int).astype(str))
            _add(rows, name, "correct_score", "poisson_top1", "hit_rate",
                 float((df["top_score_1"] == actual_score).mean()), n)

        if "corners_reg" in df.columns and "totalCorners" in df.columns:
            sub = df.dropna(subset=["corners_reg", "totalCorners"])
            if len(sub):
                yt_c = sub["totalCorners"].to_numpy(dtype=float)
                pred_c = sub["corners_reg"].to_numpy(dtype=float)
                _add(rows, name, "corners", "regressor", "mae", mean_absolute_error(yt_c, pred_c), len(sub))
                _add(rows, name, "corners", "regressor", "rmse", float(np.sqrt(mean_squared_error(yt_c, pred_c))), len(sub))
                for line in (8.5, 9.5, 10.5, 11.5):
                    col = f"p_over{line}_corners"
                    if col in sub.columns:
                        p = np.clip(sub[col].to_numpy(dtype=float), EPS, 1 - EPS)
                        yy = (yt_c > line).astype(int)
                        _add(rows, name, f"corners O/U {line}", "regressor_poisson_cdf", "log_loss", _safe_logloss(yy, p), len(sub))
                        _add(rows, name, f"corners O/U {line}", "regressor_poisson_cdf", "brier", brier_score_loss(yy, p), len(sub))

        if "most_likely_total" in df.columns:
            sub = df.dropna(subset=["most_likely_total"])
            if len(sub):
                hit = (sub["most_likely_total"].astype(int) == sub["totalGoals"].astype(int)).mean()
                _add(rows, name, "total_goals", "poisson_mode", "hit_rate", float(hit), len(sub))

        if "p_ah_home_win" in df.columns and "ah_line" in df.columns:
            sub = df.dropna(subset=["ah_line", "p_ah_home_win"]).copy()
            if len(sub):
                adj = (sub["fullTimeHomeGoals"] - sub["fullTimeAwayGoals"]) + sub["ah_line"]
                actual_cat = np.where(adj > 1e-9, "W", np.where(np.abs(adj) <= 1e-9, "P", "L"))
                pred_p = sub[["p_ah_home_win", "p_ah_push", "p_ah_home_lose"]].to_numpy(dtype=float)
                pred_cat = np.array(["W", "P", "L"])[pred_p.argmax(axis=1)]
                _add(rows, name, "asian_handicap", "poisson", "accuracy",
                     accuracy_score(actual_cat, pred_cat), len(sub))

        for label, prefix in [("max_close", "odds_max_close"), ("avg_close", "odds_avg_close")]:
            bets, hit, profit, yld = _value_roi(df, prefix, {"H": "pH", "D": "pD", "A": "pA"})
            if bets:
                _add(rows, name, "value_1x2_edge>0.05", label, "n_bets", bets, n)
                _add(rows, name, "value_1x2_edge>0.05", label, "hit_rate", hit, n)
                _add(rows, name, "value_1x2_edge>0.05", label, "profit_units", profit, n)
                _add(rows, name, "value_1x2_edge>0.05", label, "yield", yld, n)
    return pd.DataFrame(rows)


def reliability_table(preds: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Calibration bins: mean predicted vs observed frequency, per class/market.

    1X2 is reported per outcome class (H/D/A as binary problems) plus a
    top-label table (confidence of the argmax pick vs its hit rate).
    BTTS is binary. Fixed-width bins [0,0.1), ..., [0.9,1.0].
    """
    rows: list[dict] = []

    def add_bins(league, market, model, label, p, y):
        p = np.asarray(p, dtype=float); y = np.asarray(y, dtype=float)
        ok = np.isfinite(p) & np.isfinite(y)
        p, y = p[ok], y[ok]
        if len(p) == 0:
            return
        idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
        for b in range(n_bins):
            m = idx == b
            if m.sum() == 0:
                continue
            rows.append({
                "league": league, "market": market, "model": model, "class_label": label,
                "bin_lo": b / n_bins, "bin_hi": (b + 1) / n_bins, "n": int(m.sum()),
                "mean_pred": float(p[m].mean()), "obs_freq": float(y[m].mean()),
            })

    groups = list(preds.groupby("league")) + [("ALL", preds)]
    for league, df in groups:
        if "y_1x2" in df.columns:
            y = df["y_1x2"].astype(int).to_numpy()
            for model, cols in [("gbm", ["pH", "pD", "pA"]), ("poisson", ["pH_pois", "pD_pois", "pA_pois"])]:
                if not all(c in df.columns for c in cols):
                    continue
                p = df[cols].to_numpy(dtype=float)
                for ci, lab in enumerate(["H", "D", "A"]):
                    add_bins(league, "1X2", model, lab, p[:, ci], (y == ci).astype(float))
                # top-label calibration
                conf = p.max(axis=1); hit = (p.argmax(axis=1) == y).astype(float)
                add_bins(league, "1X2_top_label", model, "argmax", conf, hit)
        if "btts" in df.columns:
            yb = df["btts"].astype(float).to_numpy()
            for model, col in [("gbm", "p_btts"), ("poisson", "p_btts_pois")]:
                if col in df.columns:
                    add_bins(league, "BTTS", model, "BTTS", df[col].to_numpy(dtype=float), yb)
    return pd.DataFrame(rows, columns=["league", "market", "model", "class_label",
                                       "bin_lo", "bin_hi", "n", "mean_pred", "obs_freq"])


def render_report(metrics: pd.DataFrame, leagues: list[str]) -> str:
    lines = ["# Backtest metrics (walk-forward)", "",
             "Model log-loss/Brier/accuracy per market; `market_avg_mixed` is the "
             "overround-normalised bookmaker benchmark (closing average where available, "
             "else opening average / Bet365). Lower is better except accuracy/hit_rate/yield.", ""]
    if metrics.empty:
        return "\n".join(lines + ["_No metrics produced._", ""])
    for league in leagues + ["ALL"]:
        sub = metrics[metrics["league"] == league]
        if sub.empty:
            continue
        lines += [f"## {league}", ""]
        piv = sub.pivot_table(index=["market", "model"], columns="metric", values="value", aggfunc="first")
        cols = [c for c in ["log_loss", "rps", "brier", "brier_multiclass", "accuracy", "mae", "rmse", "hit_rate", "yield", "n_bets", "profit_units"] if c in piv.columns]
        header = "| market | model | " + " | ".join(cols) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(cols) + 2))
        for (market, model), row in piv[cols].iterrows():
            cells = [market, model] + [(f"{v:.4f}" if isinstance(v, float) else str(v)) for v in row.tolist()]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        lines.append("")
    lines += ["_Notes: sub-1.5 O/U lines (0.5) and markets without in-file bookmaker odds have no market "
              "benchmark. The market benchmark uses closing average odds where available "
              "(2019/20+), else opening average / Bet365. Pinnacle-derived columns are excluded "
              "(site flags Pinnacle unreliable since Jul 2025); Avg is the site's own average._", ""]
    return "\n".join(lines)
