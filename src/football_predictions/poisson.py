"""Poisson attack/defence model with Dixon-Coles low-score correction.

Parameterisation fix vs legacy: attack/defence are constrained to sum to
zero over teams by construction — the last team's parameter is
``-sum(others)`` and is actually the one indexed for that team.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson


@dataclass
class PoissonModel:
    params: dict[str, tuple[float, float]]  # team -> (attack, defence)
    home_adv: float
    rho: float = 0.0
    # Venue-split experiment: params_home/params_away override params by venue.
    params_home: dict[str, tuple[float, float]] | None = None
    params_away: dict[str, tuple[float, float]] | None = None

    @property
    def teams(self) -> set[str]:
        return set(self.params)

    def lambdas(self, home_team: str, away_team: str) -> tuple[float, float]:
        if self.params_home is not None and home_team in self.params_home:
            att_h = self.params_home[home_team][0]
        else:
            att_h = self.params[home_team][0]
        if self.params_away is not None and away_team in self.params_away:
            dfn_a = self.params_away[away_team][1]
        else:
            dfn_a = self.params[away_team][1]
        if self.params_away is not None and away_team in self.params_away:
            att_a = self.params_away[away_team][0]
        else:
            att_a = self.params[away_team][0]
        if self.params_home is not None and home_team in self.params_home:
            dfn_h = self.params_home[home_team][1]
        else:
            dfn_h = self.params[home_team][1]
        return float(np.exp(att_h + dfn_a + self.home_adv)), float(np.exp(att_a + dfn_h))

    def score_matrix(self, home_team: str, away_team: str, max_goals: int = 10) -> np.ndarray:
        lh, la = self.lambdas(home_team, away_team)
        return score_matrix(lh, la, rho=self.rho, max_goals=max_goals)


def _tau(x: np.ndarray, y: np.ndarray, lh: float, la: float, rho: float) -> np.ndarray:
    """Dixon-Coles adjustment factors for a grid of home goals x, away goals y."""
    tau = np.ones_like(x, dtype=float)
    tau[(x == 0) & (y == 0)] = 1.0 - lh * la * rho
    tau[(x == 0) & (y == 1)] = 1.0 + x[(x == 0) & (y == 1)] * 0 + lh * rho
    tau[(x == 1) & (y == 0)] = 1.0 + la * rho
    tau[(x == 1) & (y == 1)] = 1.0 - rho
    return tau


def score_matrix(lh: float, la: float, rho: float = 0.0, max_goals: int = 10) -> np.ndarray:
    goals = np.arange(max_goals + 1)
    ph = poisson.pmf(goals, max(lh, 1e-6))
    pa = poisson.pmf(goals, max(la, 1e-6))
    mat = np.outer(ph, pa)
    if rho != 0.0:
        xx, yy = np.meshgrid(goals, goals, indexing="ij")
        mat = mat * np.clip(_tau(xx, yy, lh, la, rho), 1e-9, None)
    total = mat.sum()
    return mat / total if total > 0 else mat


def poisson_over_prob(lam: float, line: float) -> float:
    """P(total > line) for Poisson(lam); line is a half-integer like 2.5."""
    return float(1.0 - poisson.cdf(int(np.floor(line)), max(float(lam), 0.1)))


def fit_poisson(df, fit_rho: bool = True, half_life_days: float | None = None,
                venue_split: bool = False):
    """MLE attack/defence per team + single home-advantage term (+ DC rho).

    half_life_days: optional exponential recency weighting (Phase 5 Exp 4);
    None = unweighted (Phase 3 baseline).
    venue_split: additionally fit separate home-only / away-only parameter
    sets (experiment; falls back to pooled params for unseen teams).
    """
    teams = sorted(set(df["homeTeam"]) | set(df["awayTeam"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    if n < 2:
        raise ValueError("need at least two teams to fit Poisson model")
    hi = df["homeTeam"].map(idx).to_numpy()
    ai = df["awayTeam"].map(idx).to_numpy()
    gh = df["fullTimeHomeGoals"].to_numpy(dtype=float)
    ga = df["fullTimeAwayGoals"].to_numpy(dtype=float)

    def unpack(p: np.ndarray):
        att = np.append(p[: n - 1], -p[: n - 1].sum())
        dfn = np.append(p[n - 1 : 2 * n - 2], -p[n - 1 : 2 * n - 2].sum())
        return att, dfn, p[2 * n - 2]

    if half_life_days is not None and "date" in df.columns:
        ref = pd.to_datetime(df["date"]).max()
        age_days = (ref - pd.to_datetime(df["date"])).dt.days.to_numpy(dtype=float)
        weights = np.power(0.5, age_days / float(half_life_days))
    else:
        weights = np.ones(len(df))

    def nll(p: np.ndarray) -> float:
        att, dfn, home = unpack(p)
        lh = np.exp(att[hi] + dfn[ai] + home)
        la = np.exp(att[ai] + dfn[hi])
        return float(-(weights * (poisson.logpmf(gh, lh) + poisson.logpmf(ga, la))).sum())

    p0 = np.concatenate([np.zeros(2 * n - 2), [0.2]])
    res = minimize(nll, p0, method="L-BFGS-B")
    if not res.success and res.fun is None:
        raise RuntimeError(f"Poisson fit failed: {res.message}")
    att, dfn, home = unpack(res.x)
    model = PoissonModel(
        params={t: (float(att[i]), float(dfn[i])) for i, t in enumerate(teams)},
        home_adv=float(home),
    )

    if fit_rho:
        lh_all, la_all = [], []
        for h, a in zip(df["homeTeam"], df["awayTeam"]):
            lh, la = model.lambdas(h, a)
            lh_all.append(lh); la_all.append(la)
        lh_all = np.array(lh_all); la_all = np.array(la_all)

        def dc_nll(rho: float) -> float:
            ll = poisson.logpmf(gh, lh_all) + poisson.logpmf(ga, la_all)
            tau = np.ones_like(gh)
            m00 = (gh == 0) & (ga == 0); m01 = (gh == 0) & (ga == 1)
            m10 = (gh == 1) & (ga == 0); m11 = (gh == 1) & (ga == 1)
            tau[m00] = 1.0 - lh_all[m00] * la_all[m00] * rho
            tau[m01] = 1.0 + lh_all[m01] * rho
            tau[m10] = 1.0 + la_all[m10] * rho
            tau[m11] = 1.0 - rho
            return float(-(ll + np.log(np.clip(tau, 1e-9, None))).sum())

        rho_res = minimize_scalar(dc_nll, bounds=(-0.9, 0.9), method="bounded")
        model.rho = float(rho_res.x)

    if venue_split:
        # FAST estimator (replaces per-team MLE refits, which took ~10x longer):
        # per-team venue offsets from recency-weighted residuals vs the pooled
        # model, shrunk toward zero by matches/(matches+25). Closed-form.
        lh0, la0 = [], []
        for h, a in zip(df["homeTeam"], df["awayTeam"]):
            x, y = model.lambdas(h, a)
            lh0.append(x); la0.append(y)
        lh0 = np.array(lh0); la0 = np.array(la0)
        home_params: dict[str, tuple[float, float]] = {}
        away_params: dict[str, tuple[float, float]] = {}
        for team in teams:
            att0, dfn0 = model.params[team]
            # attack offset at home: log(obs GF / pred GF) over home matches
            m_h = (df["homeTeam"] == team).to_numpy()
            if m_h.sum() >= 5:
                w_h = weights[m_h]
                obs = float((weights[m_h] * gh[m_h]).sum()); pred = float((w_h * lh0[m_h]).sum())
                if pred > 0 and obs > 0:
                    s = w_h.sum() / (w_h.sum() + 25.0)
                    home_params[team] = (att0 + s * float(np.log(obs / pred)), dfn0)
                # defence offset at home: goals conceded vs predicted (away goals)
                obs_c = float((w_h * ga[m_h]).sum()); pred_c = float((w_h * la0[m_h]).sum())
                if pred_c > 0 and obs_c > 0 and team in home_params:
                    s = w_h.sum() / (w_h.sum() + 25.0)
                    a0, _ = home_params[team]
                    home_params[team] = (a0, dfn0 + s * float(np.log(obs_c / pred_c)))
            m_a = (df["awayTeam"] == team).to_numpy()
            if m_a.sum() >= 5:
                w_a = weights[m_a]
                obs = float((w_a * ga[m_a]).sum()); pred = float((w_a * la0[m_a]).sum())
                if pred > 0 and obs > 0:
                    s = w_a.sum() / (w_a.sum() + 25.0)
                    away_params[team] = (att0 + s * float(np.log(obs / pred)), dfn0)
                obs_c = float((w_a * gh[m_a]).sum()); pred_c = float((w_a * lh0[m_a]).sum())
                if pred_c > 0 and obs_c > 0 and team in away_params:
                    s = w_a.sum() / (w_a.sum() + 25.0)
                    a0, _ = away_params[team]
                    away_params[team] = (a0, dfn0 + s * float(np.log(obs_c / pred_c)))
        model.params_home = home_params or None
        model.params_away = away_params or None
    return model
