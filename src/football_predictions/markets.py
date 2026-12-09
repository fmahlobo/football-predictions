"""Market derivation from probability vectors / score matrices, plus the
bookmaker benchmark (odds are never model features in the baseline)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import OU_LINES_EXTENDED

DC_OUTCOMES = ("1X", "12", "X2")


def double_chance(p_h: float, p_d: float, p_a: float) -> dict[str, float]:
    return {"dc_1x": p_h + p_d, "dc_12": p_h + p_a, "dc_x2": p_d + p_a}


def score_matrix_markets(mat: np.ndarray, ah_line: float = float("nan")) -> dict:
    """All expanded markets from one Poisson/Dixon-Coles score matrix.

    mat[x, y] = P(home scores x, away scores y).
    """
    goals = np.arange(mat.shape[0])
    diff = goals[:, None] - goals[None, :]
    total = goals[:, None] + goals[None, :]
    p_h, p_d, p_a = float(mat[diff > 0].sum()), float(mat[diff == 0].sum()), float(mat[diff < 0].sum())

    flat = np.argsort(mat.ravel())[::-1]
    top_scores = []
    for k in flat[:3]:
        x, y = np.unravel_index(k, mat.shape)
        top_scores.append((f"{x}-{y}", float(mat[x, y])))

    out: dict = {
        "pH_pois": p_h, "pD_pois": p_d, "pA_pois": p_a,
        "p_btts_pois": float(mat[1:, 1:].sum()),
        "p_home_by2plus": float(mat[diff >= 2].sum()),
        "p_home_by1": float(mat[diff == 1].sum()),
        "p_away_by1": float(mat[diff == -1].sum()),
        "p_away_by2plus": float(mat[diff <= -2].sum()),
        "top_score_1": top_scores[0][0], "p_top_score_1": top_scores[0][1],
        "top_score_2": top_scores[1][0], "p_top_score_2": top_scores[1][1],
        "top_score_3": top_scores[2][0], "p_top_score_3": top_scores[2][1],
        "exp_goals_home": float((mat.sum(axis=1) * goals).sum()),
        "exp_goals_away": float((mat.sum(axis=0) * goals).sum()),
    }
    total_dist = np.bincount(total.ravel(), weights=mat.ravel(), minlength=2 * mat.shape[0])
    mode_total = int(np.argmax(total_dist))
    out["exp_total_goals"] = out["exp_goals_home"] + out["exp_goals_away"]
    out["most_likely_total"] = mode_total
    out["p_most_likely_total"] = float(total_dist[mode_total])
    out.update(double_chance(p_h, p_d, p_a))
    for line in OU_LINES_EXTENDED:
        out[f"p_over{line}_pois"] = float(mat[total > line].sum())

    if ah_line is not None and not (isinstance(ah_line, float) and np.isnan(ah_line)):
        adj = diff + float(ah_line)  # home handicap line, e.g. -1.5
        out["p_ah_home_win"] = float(mat[adj > 1e-9].sum())
        out["p_ah_push"] = float(mat[np.abs(adj) <= 1e-9].sum())
        out["p_ah_home_lose"] = float(mat[adj < -1e-9].sum())
    else:
        out["p_ah_home_win"] = out["p_ah_push"] = out["p_ah_home_lose"] = np.nan
    return out


def add_odds_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Market benchmark implied probabilities + edge columns, from odds already in df."""
    out = df.copy()

    def col(name: str) -> pd.Series:
        if name in out.columns:
            return pd.to_numeric(out[name], errors="coerce")
        return pd.Series(np.nan, index=out.index, dtype=float)

    # Benchmark: closing average first, then opening average, then Bet365.
    sources = [
        ("odds_avg_close_h", "odds_avg_close_d", "odds_avg_close_a"),
        ("odds_avg_h", "odds_avg_d", "odds_avg_a"),
        ("odds_b365_close_h", "odds_b365_close_d", "odds_b365_close_a"),
        ("odds_b365_h", "odds_b365_d", "odds_b365_a"),
    ]
    mkt = {k: pd.Series(np.nan, index=out.index, dtype=float) for k in ("mkt_pH", "mkt_pD", "mkt_pA")}
    filled = pd.Series(False, index=out.index)
    for h_c, d_c, a_c in sources:
        h, d, a = col(h_c).astype(float), col(d_c).astype(float), col(a_c).astype(float)
        ok = (~filled) & h.notna() & d.notna() & a.notna() & (h > 1) & (d > 1) & (a > 1)
        if ok.any():
            ph = (1 / h[ok]) / ((1 / h[ok]) + (1 / d[ok]) + (1 / a[ok]))
            pd_ = (1 / d[ok]) / ((1 / h[ok]) + (1 / d[ok]) + (1 / a[ok]))
            mkt["mkt_pH"].loc[ok] = ph; mkt["mkt_pD"].loc[ok] = pd_; mkt["mkt_pA"].loc[ok] = 1 - ph - pd_
            filled.loc[ok] = True
    for k, v in mkt.items():
        out[k] = v

    for prefix, label in [("odds_max_close", "max_close"), ("odds_max", "max"), ("odds_avg_close", "avg_close")]:
        for suf, pcol in (("h", "pH"), ("d", "pD"), ("a", "pA")):
            odds = col(f"{prefix}_{suf}").astype(float)
            p = out[pcol] if pcol in out.columns else pd.Series(np.nan, index=out.index)
            out[f"edge_{label}_{suf}"] = p * odds - 1.0

    # Over 2.5 market implied probability: closing average first, then closing
    # Bet365, then opening average. Initialise once — re-filling only rows
    # still NaN — so earlier (closing) sources are never wiped by later ones.
    out["mkt_p_over25"] = pd.Series(np.nan, index=out.index, dtype=float)
    for src_over, src_under in [
        ("odds_avg_close_over25", "odds_avg_close_under25"),
        ("odds_b365_close_over25", "odds_b365_close_under25"),
        ("odds_avg_over25", "odds_avg_under25"),
    ]:
        o, u = col(src_over).astype(float), col(src_under).astype(float)
        ok = o.notna() & u.notna() & (o > 1) & (u > 1) & out["mkt_p_over25"].isna()
        if ok.any():
            out.loc[ok, "mkt_p_over25"] = ((1 / o) / ((1 / o) + (1 / u)))[ok]
    return out
