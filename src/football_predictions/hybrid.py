"""Hybrid predictions for fixtures outside the modeled leagues.

For a game in a competition without a GBM model (Europa/Conference League,
domestic cups, …) each team's strength is taken from its *domestic* league:
recency-weighted Poisson attack/defence ratings (same fit as the main
models) built over a rating pool of domestic leagues. Cross-league lambdas
use the pooled home/away scoring levels, so the resulting score matrix and
derived markets (BTTS, totals, top score) use the existing markets code.

Tiers: A = both teams from modeled leagues, B = both teams found in the
rating pool (at least one only in a pool league), C = a team with no
domestic data at all (listed only, no invented probability).
Probabilities are experimental until the prediction ledger (prediction_log)
accumulates settled European/cup results to calibrate against. Where Odds
API prices are fetched for the competition they are recorded separately
and blended 70% model / 30% de-vigged market for the headline probability.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import data as data_mod
from .config import DEFAULT_LEAGUES
from .fixture_ingestion import canonical_team
from .markets import score_matrix_markets
from .poisson import fit_poisson, score_matrix

MODELED_CODES = list(DEFAULT_LEAGUES)  # incl. E2 League One
MODEL_SET = set(MODELED_CODES)
# Extra seasonal (mmz4281) top divisions used only for ratings.
# NOTE: mmz DK1.csv is actually German 2. Bundesliga data on the server;
# Denmark's Superliga is new/DNK.csv (below) — verified 2026-12-10.
POOL_MMZ_EXTRA = ["SC0", "G1", "T1", "P2"]
# football-data "new/<CODE>.csv" single-file multi-season datasets.
# NOTE: server quirks verified 2026-12-10 — new/ISL.csv is byte-identical to
# new/IRL.csv (Ireland served under both) and new/ARM.csv is Argentina, not
# Armenia. Both excluded; Icelandic/Armenian teams are Tier C for now.
POOL_NEW = ["AUT", "DNK", "FIN", "IRL", "NOR", "POL", "ROU", "SWE", "SWZ"]
ALL_POOL_CODES = MODELED_CODES + POOL_MMZ_EXTRA + POOL_NEW

COMPETITION_CODES = {
    "Europa League": "UEL",
    "Conference League": "UECL",
    "Champions League": "UCL",
}

MARKET_WEIGHT = 0.30
_RATING_CLAMP = 1.5


def ensure_pool_data(data_root: Path) -> None:
    """Download any missing rating-pool league files (existing valid files are kept)."""
    from .download import download_all, download_new_league

    download_all(MODELED_CODES + POOL_MMZ_EXTRA, "1314", root=Path(data_root))
    for code in POOL_NEW:
        try:
            download_new_league(code, Path(data_root))
        except Exception as exc:  # keep going: missing pool league only loses its teams
            print(f"  ! rating pool {code}: {exc}")


def _load_new_matches(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["date", "homeTeam", "awayTeam",
                                     "fullTimeHomeGoals", "fullTimeAwayGoals"])
    df = pd.read_csv(path, low_memory=False)
    rename = {"Date": "date", "Home": "homeTeam", "Away": "awayTeam",
              "HG": "fullTimeHomeGoals", "AG": "fullTimeAwayGoals"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    needed = ["date", "homeTeam", "awayTeam", "fullTimeHomeGoals", "fullTimeAwayGoals"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame(columns=needed)
    df = df[needed].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    df["fullTimeHomeGoals"] = pd.to_numeric(df["fullTimeHomeGoals"], errors="coerce")
    df["fullTimeAwayGoals"] = pd.to_numeric(df["fullTimeAwayGoals"], errors="coerce")
    df = df.dropna(subset=["date", "homeTeam", "awayTeam", "fullTimeHomeGoals", "fullTimeAwayGoals"])
    return df.reset_index(drop=True)


def load_pool_matches(code: str, data_root: Path) -> pd.DataFrame:
    data_root = Path(data_root)
    if code in POOL_NEW:
        return _load_new_matches(data_root / code / "current.csv")
    try:
        played, _ = data_mod.split_played_fixtures(data_mod.load_league(code, data_root))
        return played
    except Exception:
        return pd.DataFrame(columns=["date", "homeTeam", "awayTeam",
                                     "fullTimeHomeGoals", "fullTimeAwayGoals"])


def build_ratings(data_root: Path, half_life_days: float = 730.0,
                  lookback_days: int = 365 * 6) -> dict:
    """Poisson attack/defence per team across the pool; modeled leagues win team mapping."""
    team_ratings: dict[str, tuple[str, float, float]] = {}
    league_models: dict[str, object] = {}
    total_hg = total_ag = total_matches = 0
    rho_weighted = 0.0
    for code in ALL_POOL_CODES:
        matches = load_pool_matches(code, Path(data_root))
        if not len(matches):
            continue
        matches = matches.copy()
        matches["date"] = pd.to_datetime(matches["date"])
        cutoff = matches["date"].max() - pd.Timedelta(days=lookback_days)
        matches = matches[matches["date"] >= cutoff]
        if len(matches) < 24:
            continue
        try:
            model = fit_poisson(matches, half_life_days=half_life_days)
        except Exception as exc:
            print(f"  ! rating pool fit {code}: {exc}")
            continue
        league_models[code] = model
        total_hg += float(matches["fullTimeHomeGoals"].sum())
        total_ag += float(matches["fullTimeAwayGoals"].sum())
        total_matches += len(matches)
        rho_weighted += float(model.rho) * len(matches)
        for team, (att, dfn) in model.params.items():
            if team not in team_ratings:  # modeled leagues are processed first and win
                team_ratings[team] = (code,
                                      float(np.clip(att, -_RATING_CLAMP, _RATING_CLAMP)),
                                      float(np.clip(dfn, -_RATING_CLAMP, _RATING_CLAMP)))
    # SofaScore-derived ratings for countries football-data lacks (see
    # sofascore_pool): only fill teams the pool does not already cover.
    # Failures degrade silently to pool-only ratings.
    try:
        from .sofascore_pool import load_sofascore_ratings

        known = set(team_ratings)
        for raw, (code, att, dfn) in load_sofascore_ratings(Path(data_root)).items():
            canon, status, _ = canonical_team(raw, known)
            key = canon if status in ("exact", "alias") else raw
            if key not in team_ratings:
                team_ratings[key] = (code, float(att), float(dfn))
                known.add(key)
    except Exception as exc:
        print(f"  ! SofaScore pool ratings unavailable ({exc}) — continuing without")
    return {
        "team_ratings": team_ratings,
        "league_models": league_models,
        "known_teams": set(team_ratings),
        "mu_home": (total_hg / total_matches) if total_matches else 1.45,
        "mu_away": (total_ag / total_matches) if total_matches else 1.15,
        "rho": (rho_weighted / total_matches) if total_matches else 0.0,
    }


def _resolve(name: str, ratings: dict) -> str | None:
    canon, status, _ = canonical_team(str(name), ratings["known_teams"])
    return canon if status in ("exact", "alias") else None


def predict_hybrid(home_raw: str, away_raw: str, ratings: dict,
                   market_probs: tuple[float, float, float] | None = None) -> dict:
    home_c = _resolve(home_raw, ratings)
    away_c = _resolve(away_raw, ratings)
    tr = ratings["team_ratings"]
    home_code = tr[home_c][0] if home_c else ""
    away_code = tr[away_c][0] if away_c else ""
    base = {"home_canonical": home_c or str(home_raw), "away_canonical": away_c or str(away_raw),
            "home_league": home_code, "away_league": away_code}
    if home_c is None or away_c is None:
        return {**base, "tier": "C", "lambda_home": np.nan, "lambda_away": np.nan,
                "model_pH": np.nan, "model_pD": np.nan, "model_pA": np.nan,
                "market_pH": np.nan, "market_pD": np.nan, "market_pA": np.nan,
                "pH": np.nan, "pD": np.nan, "pA": np.nan, "pred_1x2": "", "conf_1x2": np.nan,
                "p_btts": np.nan, "top_score_1": "", "p_top_score_1": np.nan,
                "exp_total_goals": np.nan, "exp_goals_home": np.nan, "exp_goals_away": np.nan,
                "probs_source": "none"}
    _, att_h, dfn_h = tr[home_c]
    _, att_a, dfn_a = tr[away_c]
    lh = float(np.clip(ratings["mu_home"] * np.exp(att_h + dfn_a), 0.05, 6.0))
    la = float(np.clip(ratings["mu_away"] * np.exp(att_a + dfn_h), 0.05, 6.0))
    mat = score_matrix(lh, la, rho=float(ratings.get("rho", 0.0)))
    mk = score_matrix_markets(mat)
    model_p = np.array([mk["pH_pois"], mk["pD_pois"], mk["pA_pois"]], dtype=float)
    model_p = model_p / model_p.sum() if model_p.sum() > 0 else model_p
    if market_probs is not None:
        mkt = np.array(market_probs, dtype=float)
        mkt = mkt / mkt.sum() if mkt.sum() > 0 else mkt
        blended = (1 - MARKET_WEIGHT) * model_p + MARKET_WEIGHT * mkt
        blended = blended / blended.sum()
        source = "model+market"
    else:
        mkt = np.array([np.nan, np.nan, np.nan])
        blended = model_p
        source = "model"
    pick = int(np.argmax(blended))
    tier = "A" if home_code in MODEL_SET and away_code in MODEL_SET else "B"
    return {**base, "tier": tier, "lambda_home": lh, "lambda_away": la,
            "model_pH": float(model_p[0]), "model_pD": float(model_p[1]), "model_pA": float(model_p[2]),
            "market_pH": float(mkt[0]), "market_pD": float(mkt[1]), "market_pA": float(mkt[2]),
            "pH": float(blended[0]), "pD": float(blended[1]), "pA": float(blended[2]),
            "pred_1x2": "HDA"[pick], "conf_1x2": float(blended[pick]),
            "p_btts": float(mk["p_btts_pois"]), "top_score_1": mk["top_score_1"],
            "p_top_score_1": float(mk["p_top_score_1"]),
            "exp_total_goals": float(mk["exp_total_goals"]),
            "exp_goals_home": float(mk["exp_goals_home"]), "exp_goals_away": float(mk["exp_goals_away"]),
            "probs_source": source}


def _market_index(odds_by_comp: dict[str, pd.DataFrame], ratings: dict) -> dict:
    """(date, comp_code, canon_home, canon_away) -> (devig probs, median odds tuple)."""
    index: dict[tuple, tuple] = {}
    known = ratings["known_teams"]
    for code, odds_df in odds_by_comp.items():
        if odds_df is None or not len(odds_df):
            continue
        for ev in odds_df.itertuples():
            ch, sh, _ = canonical_team(str(ev.home_team), known)
            ca, sa, _ = canonical_team(str(ev.away_team), known)
            home_c = ch if sh in ("exact", "alias") else str(ev.home_team)
            away_c = ca if sa in ("exact", "alias") else str(ev.away_team)
            med = (float(ev.odds_median_h), float(ev.odds_median_d), float(ev.odds_median_a))
            inv = np.array([1.0 / m for m in med])
            probs = tuple((inv / inv.sum()).tolist())
            index[(str(ev.date)[:10], code, home_c, away_c)] = (probs, med)
    return index


def hybrid_predictions_for_fixtures(fixtures: pd.DataFrame, data_root: Path,
                                    odds_client=None, ensure_data: bool = True) -> pd.DataFrame:
    """Add hybrid prediction columns to non-modeled fixture rows (date, competition, home, away, time)."""
    if ensure_data:
        ensure_pool_data(Path(data_root))
    ratings = build_ratings(Path(data_root))
    odds_by_comp: dict[str, pd.DataFrame] = {}
    if odds_client is not None and getattr(odds_client, "api_key", ""):
        wanted = {COMPETITION_CODES.get(str(c)) for c in fixtures.get("competition", pd.Series(dtype=str)).unique()}
        for code in sorted(c for c in wanted if c):
            try:
                odds_by_comp[code] = odds_client.fetch_league(code)
            except Exception as exc:
                print(f"  ! hybrid odds {code} failed ({exc}) — model-only probabilities")
    market_index = _market_index(odds_by_comp, ratings)

    out = fixtures.copy()
    new_cols = ["tier", "home_league", "away_league", "home_canonical", "away_canonical",
                "lambda_home", "lambda_away", "pH", "pD", "pA",
                "model_pH", "model_pD", "model_pA", "market_pH", "market_pD", "market_pA",
                "pred_1x2", "conf_1x2", "p_btts", "top_score_1", "p_top_score_1",
                "exp_total_goals", "exp_goals_home", "exp_goals_away", "probs_source",
                "odds_median_h", "odds_median_d", "odds_median_a"]
    for col in new_cols:
        if col not in out.columns:
            out[col] = pd.Series([np.nan] * len(out), index=out.index, dtype=object)
    for i, r in out.iterrows():
        comp = str(r.get("competition", ""))
        code = COMPETITION_CODES.get(comp, comp)
        home_c = _resolve(str(r.get("home", "")), ratings)
        away_c = _resolve(str(r.get("away", "")), ratings)
        m_probs, m_med = None, (np.nan, np.nan, np.nan)
        if home_c and away_c:
            hit = market_index.get((str(r.get("date"))[:10], code, home_c, away_c))
            if hit:
                m_probs, m_med = hit
        pred = predict_hybrid(str(r.get("home", "")), str(r.get("away", "")), ratings,
                              market_probs=m_probs)
        for col in new_cols:
            if col in pred:
                out.at[i, col] = pred[col]
        if m_probs is not None:
            out.at[i, "odds_median_h"], out.at[i, "odds_median_d"], out.at[i, "odds_median_a"] = m_med
    return out


def ledger_rows_from_hybrid(hybrid_df: pd.DataFrame) -> pd.DataFrame:
    """Ledger-shaped rows for hybrid predictions (source='hybrid')."""
    rows = []
    for r in hybrid_df.itertuples():
        comp = str(getattr(r, "competition", "") or "")
        blended_market = str(getattr(r, "probs_source", "") or "") == "model+market"
        rows.append({
            "date": str(getattr(r, "date", ""))[:10], "time": getattr(r, "time", ""),
            "league": COMPETITION_CODES.get(comp, comp), "competition": comp,
            "home": getattr(r, "home_canonical", "") or getattr(r, "home", ""),
            "away": getattr(r, "away_canonical", "") or getattr(r, "away", ""),
            "source": "hybrid", "tier": getattr(r, "tier", "C"),
            "model_kind": "hybrid_poisson_market" if blended_market else "hybrid_poisson",
            "trained_through": "", "pH": getattr(r, "pH", np.nan),
            "pD": getattr(r, "pD", np.nan), "pA": getattr(r, "pA", np.nan),
            "model_pH": getattr(r, "model_pH", np.nan), "model_pD": getattr(r, "model_pD", np.nan),
            "model_pA": getattr(r, "model_pA", np.nan),
            "market_pH": getattr(r, "market_pH", np.nan), "market_pD": getattr(r, "market_pD", np.nan),
            "market_pA": getattr(r, "market_pA", np.nan),
            "pred_1x2": getattr(r, "pred_1x2", ""), "conf_1x2": getattr(r, "conf_1x2", np.nan),
            "p_btts": getattr(r, "p_btts", np.nan), "top_score_1": getattr(r, "top_score_1", ""),
            "exp_total_goals": getattr(r, "exp_total_goals", np.nan),
            "lambda_home": getattr(r, "lambda_home", np.nan), "lambda_away": getattr(r, "lambda_away", np.nan),
            "odds_median_h": getattr(r, "odds_median_h", np.nan),
            "odds_median_d": getattr(r, "odds_median_d", np.nan),
            "odds_median_a": getattr(r, "odds_median_a", np.nan),
        })
    return pd.DataFrame(rows)


def enrich_today_unmodeled(today_df: pd.DataFrame, data_root: Path, unmodeled_path: Path,
                           odds_client=None, ledger_path: Path | None = None
                           ) -> tuple[pd.DataFrame, int, int]:
    """Hybrid predictions for today's unmodeled games: enrich the rows,
    rewrite the dashboard CSV with the new columns, and append ledger rows.

    Shared by the dashboard fetch+predict job and the CLI fetch-fixtures
    command (used by the daily/weekly scripts) so both paths predict
    identically — previously the CLI only wrote a plain listing, leaving
    today's cup/European games without probabilities.
    Returns (enriched, appended, skipped_log).
    """
    from .prediction_log import append_predictions

    enriched = hybrid_predictions_for_fixtures(today_df, Path(data_root), odds_client=odds_client)
    cols = list(today_df.columns) + [c for c in enriched.columns if c not in today_df.columns]
    enriched[cols].to_csv(unmodeled_path, index=False)
    ledger_p = Path(ledger_path) if ledger_path else Path(data_root).parent / "prediction_log.csv"
    appended, skipped_log = append_predictions(ledger_rows_from_hybrid(enriched), ledger_p)
    return enriched, appended, skipped_log
