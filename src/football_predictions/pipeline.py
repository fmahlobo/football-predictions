"""End-to-end pipeline: download (optional) -> features -> walk-forward -> metrics -> fixtures.

Resilience: each finished league is written immediately to
``clean-data/parts/<DIV>_*.csv`` and the final CSVs are assembled from all
parts present, so a failure mid-run never discards completed leagues.
Leagues with no downloaded data are skipped and reported, not fatal.
Use ``--fresh`` (backtest) to clear old parts before a run.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd

from . import data as data_mod
from .config import DEFAULT_FROM_SEASON, DEFAULT_LEAGUES, LEAGUES
from .download import download_all
from .features import FeatureConfig, build_features
from .fixture import build_fixture_features
from .markets import add_odds_columns
from .metrics import compute_metrics, reliability_table, render_report
from .fixture_ingestion import load_fixtures_csv, validate_fixtures
from .models import ModelConfig, fit_models, predict_dataframe, walk_forward
from .prediction_log import append_predictions
from .persist import SavedLeagueModel, load_league_model, model_path, save_league_model

def load_elo_tuning(path: Path) -> dict[str, FeatureConfig]:
    """Per-league FeatureConfig from elo_tuning.csv rows flagged selected=1 (or is_best)."""
    df = pd.read_csv(path)
    flag = "selected" if "selected" in df.columns else "is_best"
    sel = df[df[flag].astype(str).str.lower().isin(["1", "true", "yes"])]
    out: dict[str, FeatureConfig] = {}
    for r in sel.itertuples():
        base = FeatureConfig()
        out[str(r.league)] = FeatureConfig(
            elo_k=float(r.elo_k) if hasattr(r, "elo_k") else base.elo_k,
            elo_home_adv=float(r.elo_home_adv) if hasattr(r, "elo_home_adv") else base.elo_home_adv,
            elo_season_regression=float(r.elo_season_regression) if hasattr(r, "elo_season_regression") else base.elo_season_regression,
        )
    return out


def _league_features(div: str, root: Path, cfg: FeatureConfig, model_cfg: ModelConfig | None = None):
    played, fixtures = data_mod.split_played_fixtures(data_mod.load_league(div, root))
    if model_cfg is not None and model_cfg.feature_set == "v4" and cfg.player_strength is None:
        from .config import current_season_start_year
        from .player_data import load_player_strength

        known = {str(t) for t in set(played["homeTeam"]) | set(played["awayTeam"])}
        if len(fixtures):
            known |= {str(t) for t in set(fixtures["homeTeam"]) | set(fixtures["awayTeam"])}
        years = range(2013, current_season_start_year() + 2)
        strength = load_player_strength(div, root, known, years)
        print(f"player strength: {len(strength)} team-seasons for {div}")
        cfg = replace(cfg, player_strength=strength)
    features, ratings = build_features(played, cfg)
    return played, fixtures, features, ratings


def _read_parts(parts_dir: Path, kind: str) -> pd.DataFrame:
    files = sorted(parts_dir.glob(f"*_{kind}.csv"))
    frames = []
    for f in files:
        if f.stat().st_size == 0:
            continue
        try:
            frame = pd.read_csv(f, low_memory=False)
        except pd.errors.EmptyDataError:
            continue  # e.g. a league with no fixture predictions writes an empty file
        if len(frame.columns):
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def finalize(clean_dir: Path = Path("clean-data")) -> dict:
    """Assemble final CSVs + metrics from every per-league part present."""
    parts_dir = clean_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    all_matches = _read_parts(parts_dir, "matches")
    features_all = _read_parts(parts_dir, "features")
    preds_all = _read_parts(parts_dir, "predictions")
    # Recompute odds-derived columns at finalize time so benchmark fixes
    # propagate to previously saved parts without retraining.
    if len(preds_all):
        preds_all = add_odds_columns(preds_all)
    fx_all = _read_parts(parts_dir, "fixtures")
    leagues_present = sorted({p.name.split("_")[0] for p in parts_dir.glob("*_predictions.csv")})

    all_matches.to_csv(clean_dir / "all_matches.csv", index=False)
    features_all.to_csv(clean_dir / "features_model.csv", index=False)
    preds_all.to_csv(clean_dir / "predictions.csv", index=False)
    # Guard: parts fixtures are only written by backtest fixture prediction
    # (usually empty). predict-fixtures owns the live fixture_predictions.csv;
    # never let an empty parts assembly clobber a good live file (recurring
    # daily-run failure when the fixture fetch fails after finalize).
    fx_path = clean_dir / "fixture_predictions.csv"
    if len(fx_all) or not fx_path.exists():
        fx_all.to_csv(fx_path, index=False)
    else:
        print(f"finalize: parts have no fixtures — keeping existing {fx_path} "
              f"(predict-fixtures owns it)")

    metrics = compute_metrics(preds_all) if len(preds_all) else pd.DataFrame()
    metrics.to_csv(clean_dir / "metrics.csv", index=False)
    if len(preds_all):
        reliability_table(preds_all).to_csv(clean_dir / "reliability_bins.csv", index=False)
    (clean_dir / "metrics_report.md").write_text(render_report(metrics, leagues_present), encoding="utf-8")

    print(f"\nfinalised from parts for leagues: {', '.join(leagues_present) or '(none)'}")
    print(f"wrote {clean_dir}/all_matches.csv ({len(all_matches)} rows), "
          f"features_model.csv ({len(features_all)}), predictions.csv ({len(preds_all)}), "
          f"fixture_predictions.csv ({len(fx_all)}), metrics.csv + metrics_report.md")
    return {"all_matches": all_matches, "features": features_all, "predictions": preds_all,
            "fixtures": fx_all, "metrics": metrics, "leagues": leagues_present}


def run_backtest(
    leagues: list[str] | None = None,
    from_season: str = DEFAULT_FROM_SEASON,
    to_season: str | None = None,
    data_root: Path = Path("soccer-data"),
    clean_dir: Path = Path("clean-data"),
    model_cfg: ModelConfig = ModelConfig(),
    feature_cfg: FeatureConfig = FeatureConfig(),
    step: int = 500,
    start_frac: float = 0.5,
    download_if_missing: bool = True,
    fresh: bool = False,
    elo_tuning_file: Path | None = None,
) -> dict:
    elo_by_league = load_elo_tuning(elo_tuning_file) if elo_tuning_file else {}
    leagues = leagues or DEFAULT_LEAGUES
    clean_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = clean_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    if fresh:
        for f in parts_dir.glob("*.csv"):
            f.unlink()

    if download_if_missing:
        download_all(leagues, from_season, to_season, root=data_root)

    missing: list[str] = []
    ratings_by_league: dict[str, dict[str, float]] = {}

    for div in leagues:
        print(f"\n=== {div} ===")
        league_feature_cfg = elo_by_league.get(div, feature_cfg)
        try:
            played, fixtures, features, ratings = _league_features(div, data_root, league_feature_cfg, model_cfg)
        except FileNotFoundError as exc:
            print(f"SKIP {div}: {exc}")
            missing.append(div)
            continue
        ratings_by_league[div] = ratings
        print(f"played {len(played)}  fixtures {len(fixtures)}  "
              f"range {features['date'].min()} -> {features['date'].max()}")

        print("walk-forward backtest...")
        preds = walk_forward(features, model_cfg, start_frac=start_frac, step=step)
        preds = add_odds_columns(preds.sort_values("date", kind="stable").reset_index(drop=True)) if len(preds) else preds
        print(f"  {len(preds)} out-of-sample predictions")

        fixture_df = pd.DataFrame()
        if len(fixtures):
            print(f"training full models for {len(fixtures)} fixtures...")
            bundle = fit_models(features, model_cfg)
            fx_rows = []
            for _, r in fixtures.iterrows():
                X = build_fixture_features(r["homeTeam"], r["awayTeam"], r["date"], features, ratings, league_feature_cfg)
                if "ah_line" in fixtures.columns and pd.notna(r.get("ah_line")):
                    X["ah_line"] = r["ah_line"]
                one = predict_dataframe(bundle, X)
                one.insert(0, "away", r["awayTeam"]); one.insert(0, "home", r["homeTeam"])
                one.insert(0, "date", r["date"]); one.insert(0, "league", div)
                fx_rows.append(one)
            if fx_rows:
                fixture_df = pd.concat(fx_rows, ignore_index=True, sort=False)

        # Write this league's parts immediately (crash-safe).
        played.to_csv(parts_dir / f"{div}_matches.csv", index=False)
        features.to_csv(parts_dir / f"{div}_features.csv", index=False)
        preds.to_csv(parts_dir / f"{div}_predictions.csv", index=False)
        fixture_df.to_csv(parts_dir / f"{div}_fixtures.csv", index=False)
        print(f"  parts saved ({div}: {len(preds)} predictions, {len(fixture_df)} fixture predictions)")

    result = finalize(clean_dir)
    result["missing_leagues"] = missing
    result["ratings"] = ratings_by_league
    if missing:
        print(f"WARNING leagues with no data (skipped): {', '.join(missing)} — re-run `download` then `backtest` for them")
    return result


# ---------------------------------------------------------------------------
# Trained-model persistence + manual-CSV fixture ingestion
# ---------------------------------------------------------------------------

def _train_and_save(div: str, data_root: Path, models_dir: Path, model_cfg: ModelConfig,
                    feature_cfg: FeatureConfig) -> SavedLeagueModel:
    _, _, features, ratings = _league_features(div, data_root, feature_cfg, model_cfg)
    bundle = fit_models(features, model_cfg)
    saved = save_league_model(model_path(models_dir, div), div, bundle, ratings, features, feature_cfg)
    print(f"{div}: trained on {len(features)} matches through {saved.trained_through} -> {model_path(models_dir, div)}")
    return saved


def get_league_model(div: str, data_root: Path = Path("soccer-data"), models_dir: Path = Path("models"),
                     model_cfg: ModelConfig | None = None, feature_cfg: FeatureConfig | None = None,
                     refresh: bool = False) -> SavedLeagueModel:
    """Load the saved model for a league, training+saving it first if absent/stale-requested."""
    path = model_path(models_dir, div)
    if path.exists() and not refresh:
        return load_league_model(path)
    return _train_and_save(div, data_root, models_dir, model_cfg or ModelConfig(), feature_cfg or FeatureConfig())


def train_and_save_models(leagues: list[str], data_root: Path = Path("soccer-data"),
                          models_dir: Path = Path("models"), model_cfg: ModelConfig | None = None,
                          feature_cfg: FeatureConfig | None = None,
                          elo_by_league: dict[str, FeatureConfig] | None = None) -> dict[str, SavedLeagueModel]:
    elo_by_league = elo_by_league or {}
    out = {}
    for div in leagues:
        out[div] = _train_and_save(div, data_root, models_dir, model_cfg or ModelConfig(),
                                   elo_by_league.get(div, feature_cfg or FeatureConfig()))
    return out


def _latest_played_date(div: str, data_root: Path) -> str | None:
    try:
        played, _ = data_mod.split_played_fixtures(data_mod.load_league(div, data_root))
    except FileNotFoundError:
        return None
    return str(played["date"].max().date()) if len(played) else None


def predict_fixtures_file(fixtures_path: Path, data_root: Path = Path("soccer-data"),
                          models_dir: Path = Path("models"), clean_dir: Path = Path("clean-data"),
                          model_cfg: ModelConfig | None = None, feature_cfg: FeatureConfig | None = None,
                          refresh_models: bool = False, odds_source: bool = False,
                          odds_regions: tuple[str, ...] = ("eu",),
                          ledger_path: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Batch-predict a manual fixtures CSV. Trains+saves any missing league model first.

    odds_source=True enriches rows with The Odds API consensus prices
    (requires THE_ODDS_API_KEY env; failures degrade to unpriced rows).
    """
    fixtures = load_fixtures_csv(fixtures_path)
    if len(fixtures) and fixtures["date"].min().date() > date.today():
        _issues0 = f"no fixtures dated today ({date.today()}); first fixtures {fixtures['date'].min().date()}"
    else:
        _issues0 = None
    model_cfg = model_cfg or ModelConfig()
    feature_cfg = feature_cfg or FeatureConfig()
    issues: list[str] = [_issues0] if _issues0 else []
    saved_by_league: dict[str, SavedLeagueModel] = {}
    known_by_league: dict[str, set[str]] = {}

    for div in sorted(fixtures["league"].unique()):
        saved = get_league_model(div, data_root, models_dir, model_cfg, feature_cfg, refresh=refresh_models)
        saved_by_league[div] = saved
        latest = _latest_played_date(div, data_root)
        if latest and saved.trained_through < latest and not refresh_models:
            issues.append(f"{div}: WARNING models trained through {saved.trained_through}, "
                          f"newer played data available to {latest} — run `train-models` to refresh")
        teams = set(saved.features_state["homeTeam"]) | set(saved.features_state["awayTeam"])
        known_by_league[div] = {str(t) for t in teams}

    fixtures, v_issues = validate_fixtures(fixtures, known_by_league)
    issues.extend(v_issues)

    odds_by_league: dict[str, pd.DataFrame] = {}
    if odds_source:
        from .odds_api import OddsApiError, OddsClient

        client = OddsClient(regions=odds_regions)
        if not client.api_key:
            issues.append("odds skipped: THE_ODDS_API_KEY not set (free key at https://the-odds-api.com)")
        else:
            for div in sorted(fixtures["league"].unique()):
                try:
                    odds_by_league[div] = client.fetch_league(div)
                except OddsApiError as exc:
                    issues.append(f"{div}: odds fetch failed ({exc}) — rows left unpriced")
            if client.remaining is not None:
                issues.append(f"Odds API quota remaining: {client.remaining} credits")

    rows = []
    for r in fixtures.itertuples():
        saved = saved_by_league[r.league]
        if pd.Timestamp(r.date) <= pd.Timestamp(saved.trained_through):
            issues.append(f"{str(r.date.date())} {r.league}: WARNING fixture date is not after trained-through "
                          f"{saved.trained_through}; form/history as-of filtered, Elo/Poisson are end-of-training")
        X = build_fixture_features(r.home, r.away, r.date, saved.features_state, saved.ratings,
                                   saved.feature_cfg or feature_cfg)
        if pd.notna(r.ah_line):
            X["ah_line"] = r.ah_line
        pred = predict_dataframe(saved.bundle, X).iloc[0].to_dict()
        row_out = {"date": r.date, "league": r.league, "home": r.home, "away": r.away,
                   "time": getattr(r, "time", ""), "trained_through": saved.trained_through,
                   "model_kind": getattr(saved.bundle.config, "kind", "?"), **pred}
        if odds_by_league:
            from .odds_api import attach_odds_to_row

            row_out = attach_odds_to_row(row_out, odds_by_league.get(r.league, pd.DataFrame()),
                                         known_by_league.get(r.league, set()))
        rows.append(row_out)

    out = pd.DataFrame(rows).sort_values(["date", "league"], kind="stable").reset_index(drop=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(clean_dir / "fixture_predictions.csv", index=False)
    print(f"predicted {len(out)} fixtures -> {clean_dir / 'fixture_predictions.csv'}")
    for div, g in out.groupby("league"):
        print(f"  {div}: {len(g)} fixtures")

    # Live prediction ledger: record these predictions pre-kickoff for later
    # settling against actual results (see prediction_log.py).
    resolved_ledger = Path(ledger_path) if ledger_path else Path(clean_dir).parent / "prediction_log.csv"
    ledger_rows = pd.DataFrame([
        {"date": r.get("date"), "time": r.get("time", ""), "league": r.get("league"),
         "competition": LEAGUES.get(str(r.get("league")), str(r.get("league"))),
         "home": r.get("home"), "away": r.get("away"), "source": "model", "tier": "modeled",
         "model_kind": r.get("model_kind", ""), "trained_through": r.get("trained_through", ""),
         "pH": r.get("pH"), "pD": r.get("pD"), "pA": r.get("pA"),
         "model_pH": r.get("pH"), "model_pD": r.get("pD"), "model_pA": r.get("pA"),
         "market_pH": r.get("oddsapi_pH"), "market_pD": r.get("oddsapi_pD"), "market_pA": r.get("oddsapi_pA"),
         "pred_1x2": r.get("pred_1x2", ""), "conf_1x2": r.get("conf_1x2"),
         "p_btts": r.get("p_btts"), "top_score_1": r.get("top_score_1", ""),
         "exp_total_goals": r.get("exp_total_goals"),
         "lambda_home": r.get("exp_goals_home"), "lambda_away": r.get("exp_goals_away"),
         "odds_median_h": r.get("odds_median_h"), "odds_median_d": r.get("odds_median_d"),
         "odds_median_a": r.get("odds_median_a")}
        for r in rows
    ])
    try:
        appended, skipped_log = append_predictions(ledger_rows, resolved_ledger)
        print(f"prediction log: +{appended} new row(s), {skipped_log} skipped (duplicate/late) -> {resolved_ledger}")
    except Exception as exc:
        issues.append(f"WARNING prediction log write failed ({exc}) — predictions were NOT recorded")

    for issue in issues:
        print(f"  ! {issue}")
    return out, issues
