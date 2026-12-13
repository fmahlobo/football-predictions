"""Multibet (accumulator) suggestions from upcoming model predictions.

Legs are generated per fixture from the model's own probabilities:
- 1X2: the model's pick (with Odds API median price/edge where available)
- BTTS: Yes/No, whichever side the model favours (no BTTS odds are fetched)
- Total goals: Over/Under 2.5 on expected goals (or the Poisson matrix
  over-probability when present)

Combinations use one leg per fixture (no same-match multiples) and assume
independence between matches: combined probability = product of leg
probabilities, combined odds = product of leg odds (only when every leg
has a price), EV = combined_probability * combined_odds - 1.
These are model estimates for information only — most accumulators lose,
and no combination is a guarantee.
"""

from __future__ import annotations

import itertools
import math


def _poisson_over25(lam: float) -> float:
    """P(Poisson(lam) > 2.5) = P(X >= 3), closed form (avoids scipy import)."""
    lam = max(float(lam), 1e-6)
    return 1.0 - math.exp(-lam) * (1.0 + lam + lam * lam / 2.0)

MARKETS = ("1x2", "btts", "totals")
_PICK_LABEL = {"H": "Home win", "D": "Draw", "A": "Away win"}
_MIN_PROB = {"safe": 0.65, "balanced": 0.50, "value": 0.0}


def _f(row, key):
    v = row.get(key)
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if fv == fv else None  # NaN guard


def candidate_legs(rows: list[dict]) -> list[dict]:
    """All candidate legs from prediction rows (modeled + hybrid shapes)."""
    legs: list[dict] = []
    for r in rows:
        if r.get("actual_score"):
            continue  # finished fixture: no longer bettable
        base = {
            "date": str(r.get("date", ""))[:10],
            "time": r.get("time_sast") or r.get("time", "") or "",  # display time (SAST when provided)
            "league": r.get("league", ""), "competition": r.get("competition") or r.get("league", ""),
            "home": r.get("home", ""), "away": r.get("away", ""),
            "tier": r.get("tier", "modeled"), "source": r.get("source", "model"),
        }
        probs = [_f(r, "pH"), _f(r, "pD"), _f(r, "pA")]
        if all(p is not None for p in probs):
            pick = str(r.get("pred_1x2") or "HDA"[max(range(3), key=lambda i: probs[i])]).upper()
            if pick in _PICK_LABEL:
                pi = "HDA".index(pick)
                odds = _f(r, f"odds_median_{'hda'[pi]}")
                legs.append({**base, "market": "1x2", "selection": _PICK_LABEL[pick],
                             "prob": float(probs[pi]), "odds": odds,
                             "edge": (float(probs[pi]) * odds - 1.0) if odds else None})
        p_btts = _f(r, "p_btts")
        if p_btts is not None:
            yes = p_btts >= 0.5
            legs.append({**base, "market": "btts", "selection": "BTTS Yes" if yes else "BTTS No",
                         "prob": float(p_btts if yes else 1.0 - p_btts), "odds": None, "edge": None})
        p_over = _f(r, "p_over2.5_pois")
        if p_over is None:
            exp_total = _f(r, "exp_total_goals")
            if exp_total is not None:
                p_over = _poisson_over25(exp_total)
        if p_over is not None:
            over = p_over >= 0.5
            legs.append({**base, "market": "totals",
                         "selection": "Over 2.5 goals" if over else "Under 2.5 goals",
                         "prob": float(p_over if over else 1.0 - p_over), "odds": None, "edge": None})
    return legs


def _combo(legs: tuple[dict, ...]) -> dict:
    combined_prob = 1.0
    for leg in legs:
        combined_prob *= leg["prob"]
    odds = [leg["odds"] for leg in legs]
    combined_odds = None
    if all(o for o in odds):
        combined_odds = 1.0
        for o in odds:
            combined_odds *= float(o)
    return {
        "legs": [dict(leg) for leg in legs],
        "combined_prob": combined_prob,
        "combined_odds": combined_odds,
        "ev": (combined_prob * combined_odds - 1.0) if combined_odds else None,
        "n_legs": len(legs),
    }


def build_multibets(rows: list[dict], profile: str = "balanced", n_legs: int = 4,
                    max_suggestions: int = 5) -> dict:
    """Ranked accumulator suggestions for one profile / leg count."""
    profile = (profile or "balanced").lower()
    if profile not in _MIN_PROB:
        profile = "balanced"
    n_legs = max(2, min(int(n_legs or 4), 10))
    legs = candidate_legs(rows)
    if profile == "value":
        pool = [leg for leg in legs if leg["edge"] is not None and leg["edge"] >= 0.03]
        pool.sort(key=lambda leg: leg["edge"], reverse=True)
    else:
        pool = [leg for leg in legs if leg["prob"] >= _MIN_PROB[profile]]
        pool.sort(key=lambda leg: leg["prob"], reverse=True)
    pool = pool[:24]

    def _fixture_key(leg):
        return (leg["date"], leg["home"], leg["away"])

    _market_cap = max(2, (n_legs + 1) // 2)  # balanced stays diversified without blocking long accas

    def _valid(combo_legs) -> bool:
        if len({_fixture_key(leg) for leg in combo_legs}) != len(combo_legs):
            return False  # one leg per fixture (no same-match multiples)
        if profile == "balanced":
            per_market: dict[str, int] = {}
            for leg in combo_legs:
                per_market[leg["market"]] = per_market.get(leg["market"], 0) + 1
            if per_market and max(per_market.values()) > _market_cap:
                return False  # keep balanced profiles diversified across markets
        return True

    combos: list[dict] = []
    n_combos_est = math.comb(len(pool), n_legs) if len(pool) >= n_legs else 0
    if n_combos_est and n_combos_est <= 20000:
        for combo_legs in itertools.combinations(pool, n_legs):
            if _valid(combo_legs):
                combos.append(_combo(combo_legs))
    else:
        # Large leg counts: greedy variants forced from each of the top starting legs.
        def _score(leg):
            return leg["edge"] if profile == "value" and leg["edge"] is not None else leg["prob"]

        seen_combos = set()
        for start_idx in range(min(5, len(pool))):
            chosen = [pool[start_idx]]
            used_fixtures = {_fixture_key(pool[start_idx])}
            per_market = {pool[start_idx]["market"]: 1}
            for leg in pool:
                if len(chosen) >= n_legs:
                    break
                if _fixture_key(leg) in used_fixtures:
                    continue
                if profile == "balanced" and per_market.get(leg["market"], 0) >= _market_cap:
                    continue
                chosen.append(leg)
                used_fixtures.add(_fixture_key(leg))
                per_market[leg["market"]] = per_market.get(leg["market"], 0) + 1
            if len(chosen) == n_legs and _valid(tuple(chosen)):
                key = tuple(sorted(id(leg) for leg in chosen))
                if key not in seen_combos:
                    seen_combos.add(key)
                    combos.append(_combo(tuple(chosen)))

    if profile == "value":
        priced = [c for c in combos if c["ev"] is not None]
        ranked = sorted(priced, key=lambda c: c["ev"], reverse=True) if priced else \
            sorted(combos, key=lambda c: c["combined_prob"], reverse=True)
    else:
        ranked = sorted(combos, key=lambda c: c["combined_prob"], reverse=True)

    suggestions = []
    for i, combo in enumerate(ranked[:max_suggestions], start=1):
        suggestions.append({"name": f"#{i} {profile.title()} {combo['n_legs']}-fold", **combo})
    return {
        "profile": profile, "n_legs": n_legs,
        "candidates": len(pool), "combinations": len(combos),
        "suggestions": suggestions,
    }
