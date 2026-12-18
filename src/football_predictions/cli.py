"""CLI: download | backtest | predict."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DEFAULT_FROM_SEASON, DEFAULT_LEAGUES
from .download import download_all
from .features import FeatureConfig
from .fixture import predict_fixture
from .models import ModelConfig
from .pipeline import _latest_played_date, finalize, get_league_model, predict_fixtures_file, run_backtest, train_and_save_models


def _serve_dirs(clean_dir_arg: str | None, data_root_arg: str | None, models_dir_arg: str | None):
    """Resolve serve dirs: explicit args stay cwd-relative, defaults anchor to the project root
    (so `serve` works from any working directory, not just the project root)."""
    root = Path(__file__).resolve().parents[2]
    return (
        root,
        Path(clean_dir_arg) if clean_dir_arg else root / "clean-data",
        Path(data_root_arg) if data_root_arg else root / "soccer-data",
        Path(models_dir_arg) if models_dir_arg else root / "models",
    )


def _leagues_arg(value: str | None) -> list[str]:
    if not value:
        return DEFAULT_LEAGUES
    return [v.strip().upper() for v in value.split(",") if v.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="football-predictions",
                                     description="Football prediction pipeline (football-data.co.uk odds & results)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download season CSVs")
    p.add_argument("--leagues", default=None, help="comma-separated div codes, e.g. E0,SP1 (default: all configured)")
    p.add_argument("--from-season", default=DEFAULT_FROM_SEASON)
    p.add_argument("--to-season", default=None)
    p.add_argument("--data-root", default="soccer-data")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("backtest", help="features + walk-forward backtest + metrics + fixture predictions")
    p.add_argument("--leagues", default=None)
    p.add_argument("--from-season", default=DEFAULT_FROM_SEASON)
    p.add_argument("--to-season", default=None)
    p.add_argument("--data-root", default="soccer-data")
    p.add_argument("--clean-dir", default="clean-data")
    p.add_argument("--model", choices=["hist", "gb"], default="hist")
    # Defaults = adopted Phase-5 config (sigmoid / v2 / blend-1X2-only / HL730).
    p.add_argument("--calibration", choices=["isotonic", "sigmoid", "none"], default="sigmoid")
    p.add_argument("--feature-set", choices=["v1", "v2", "v3", "v4", "v5", "v6"], default="v5")
    p.add_argument("--blend", choices=["none", "inner"], default="inner")
    p.add_argument("--blend-btts", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--poisson-half-life-days", type=float, default=730.0)
    p.add_argument("--stacking", action="store_true", help="add OOF Poisson lambdas as GBM features")
    p.add_argument("--elo-tuning-file", default=None, help="CSV from scripts/elo_tuning.py with per-league selected Elo params")
    p.add_argument("--step", type=int, default=500)
    p.add_argument("--start-frac", type=float, default=0.5)
    p.add_argument("--no-download", action="store_true", help="do not download missing season files")
    p.add_argument("--fresh", action="store_true", help="clear previous per-league parts before running")

    p = sub.add_parser("finalize", help="assemble final CSVs/metrics from clean-data/parts/")
    p.add_argument("--clean-dir", default="clean-data")

    p = sub.add_parser("train-models", help="train full models per league and save to models/<LEAGUE>.joblib")
    p.add_argument("--leagues", default=None)
    p.add_argument("--data-root", default="soccer-data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--model", choices=["hist", "gb"], default="hist")
    p.add_argument("--elo-tuning-file", default=None)

    p = sub.add_parser("fetch-fixtures", help="fetch upcoming fixtures (Guardian + FootyStats) into a CSV")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--start", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--out", default="soccer-data/fixtures.csv")
    p.add_argument("--leagues", default=None, help="comma-separated div codes to keep, e.g. E0,SP1 (default: all mapped)")
    p.add_argument("--no-footystats", action="store_false", dest="footystats",
                   help="skip FootyStats leagues (N1/P1/B1); Guardian only")

    p = sub.add_parser("predict-fixtures", help="batch-predict a manual fixtures CSV (date,league,home,away)")
    p.add_argument("--file", required=True, help="e.g. soccer-data/fixtures.csv")
    p.add_argument("--data-root", default="soccer-data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--clean-dir", default="clean-data")
    p.add_argument("--refresh-models", action="store_true", help="retrain saved models even if present")
    p.add_argument("--odds", action="store_true", help="enrich with The Odds API consensus prices (needs THE_ODDS_API_KEY)")
    p.add_argument("--odds-regions", default="eu", help="comma-separated regions, e.g. eu,uk (default eu)")
    p.add_argument("--ledger", default=None, help="prediction log path (default: prediction_log.csv next to --clean-dir)")

    p = sub.add_parser("evaluate-predictions", help="backfill actual results into prediction_log.csv and evaluate recorded predictions")
    p.add_argument("--ledger", default="prediction_log.csv")
    p.add_argument("--data-root", default="soccer-data")
    p.add_argument("--clean-dir", default="clean-data", help="evaluation summary written here as prediction_evaluation.csv")

    p = sub.add_parser("serve", help="run the local web dashboard (default 127.0.0.1:8765)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--data-root", default=None, help="default: <project>/soccer-data")
    p.add_argument("--clean-dir", default=None, help="default: <project>/clean-data")
    p.add_argument("--models-dir", default=None, help="default: <project>/models")

    p = sub.add_parser("predict", help="predict one fixture (uses saved model if present, else trains+saves it)")
    p.add_argument("--league", required=True, help="div code, e.g. E0")
    p.add_argument("--home", required=True)
    p.add_argument("--away", required=True)
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--data-root", default="soccer-data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--model", choices=["hist", "gb"], default="hist")
    p.add_argument("--refresh-models", action="store_true", help="retrain the saved model even if present")

    args = parser.parse_args(argv)

    if args.command == "download":
        download_all(_leagues_arg(args.leagues), args.from_season, args.to_season,
                     root=Path(args.data_root), force=args.force)
        return 0

    if args.command == "backtest":
        run_backtest(
            leagues=_leagues_arg(args.leagues),
            from_season=args.from_season, to_season=args.to_season,
            data_root=Path(args.data_root), clean_dir=Path(args.clean_dir),
            model_cfg=ModelConfig(kind=args.model, calibration=args.calibration,
                                  feature_set=args.feature_set, blend=args.blend, blend_btts=args.blend_btts,
                                  poisson_half_life_days=args.poisson_half_life_days, stacking=args.stacking),
            elo_tuning_file=Path(args.elo_tuning_file) if args.elo_tuning_file else None,
            step=args.step, start_frac=args.start_frac,
            download_if_missing=not args.no_download, fresh=args.fresh,
        )
        return 0

    if args.command == "finalize":
        finalize(Path(args.clean_dir))
        return 0

    if args.command == "train-models":
        from .pipeline import load_elo_tuning

        elo = load_elo_tuning(Path(args.elo_tuning_file)) if args.elo_tuning_file else {}
        train_and_save_models(_leagues_arg(args.leagues), Path(args.data_root), Path(args.models_dir),
                              model_cfg=ModelConfig(kind=args.model), elo_by_league=elo)
        return 0

    if args.command == "fetch-fixtures":
        from datetime import date as _date

        import pandas as pd

        from .config import LEAGUES
        from .footystats_fixtures import FOOTYSTATS_LEAGUES, fetch_fixtures as fs_fetch
        from .guardian_fixtures import (
            GUARDIAN_LEAGUES,
            fetch_fixtures as guardian_fetch,
            filter_today_unmodeled,
            write_fixtures_csv,
            write_today_unmodeled_csv,
        )

        leagues = None
        if args.leagues:
            leagues = [v.strip().upper() for v in args.leagues.split(",") if v.strip()]
            unknown = [c for c in leagues if c not in LEAGUES]
            if unknown:
                raise SystemExit(f"unknown league code(s) {unknown}; known: {sorted(LEAGUES)}")
        start = _date.fromisoformat(args.start) if args.start else None
        frames = []
        pages = 0
        gstats = None
        guardian_codes = [c for c in set(GUARDIAN_LEAGUES.values()) if leagues is None or c in leagues]
        if guardian_codes:
            gf, gstats = guardian_fetch(days=args.days, start=start, leagues=guardian_codes)
            frames.append(gf)
            pages += gstats["pages_fetched"]
            if gstats.get("skipped_competitions"):
                print(f"Guardian skipped competitions: {gstats['skipped_competitions']}")
        if args.footystats:
            fs_codes = [c for c in FOOTYSTATS_LEAGUES if leagues is None or c in leagues]
            if fs_codes:
                ff, fstats = fs_fetch(days=args.days, start=start, leagues=fs_codes)
                frames.append(ff)
                pages += fstats["pages_fetched"]
                print(f"FootyStats: {fstats.get('fixtures_kept', len(ff))} fixtures from {fstats['pages_fetched']} page(s)")
        if not frames:
            print("error: no fixtures fetched (check --leagues filter)", file=sys.stderr)
            return 2
        fixtures = pd.concat(frames, ignore_index=True)
        fixtures = fixtures.drop_duplicates(subset=["date", "league", "home", "away"], keep="first")
        fixtures = fixtures.sort_values(["date", "league", "time"], kind="stable").reset_index(drop=True)
        out = write_fixtures_csv(fixtures, Path(args.out))
        print(f"fetched {len(fixtures)} fixtures from {pages} page(s) -> {out}")
        start_used = start or _date.today()
        first_date = min(fixtures["date"]) if len(fixtures) else None
        if first_date is not None and first_date > start_used:
            print(f"note: no modeled-league fixtures on {start_used} (today's other competitions are not modeled); "
                  f"first fixtures {first_date}")
        if gstats is not None:
            skipped = gstats.get("skipped_fixtures")
            unmodeled_path = write_today_unmodeled_csv(skipped, start_used,
                                                       Path(args.out).with_name("today_unmodeled.csv"))
            today_df = filter_today_unmodeled(skipped, start_used)
            print(f"also fetched {len(today_df)} game(s) on {start_used} "
                  f"in unmodeled competitions -> {unmodeled_path}")
            if len(today_df):
                # Same hybrid enrichment as the dashboard fetch+predict job:
                # today's cup/European games get (experimental) probabilities
                # and ledger rows, not just a listing.
                try:
                    from .hybrid import enrich_today_unmodeled
                    from .odds_api import OddsClient

                    data_root = Path(args.out).parent
                    enriched, appended, skipped_log = enrich_today_unmodeled(
                        today_df, data_root, unmodeled_path, odds_client=OddsClient())
                    tier_counts = enriched["tier"].value_counts().to_dict() if "tier" in enriched.columns else {}
                    print(f"hybrid predictions for {start_used}: {len(enriched)} games "
                          f"(Tier A {tier_counts.get('A', 0)}, B {tier_counts.get('B', 0)}, "
                          f"C {tier_counts.get('C', 0)}) -> {unmodeled_path}")
                    print(f"prediction log: +{appended} hybrid row(s), {skipped_log} skipped "
                          f"(duplicate/late) -> {data_root.parent / 'prediction_log.csv'}")
                except Exception as exc:
                    print(f"  ! hybrid predictions failed ({exc}) — today's games remain "
                          f"listed without probabilities")
        for code, n in fixtures.groupby("league").size().items():
            print(f"  {code}: {n}")
        return 0

    if args.command == "predict-fixtures":
        try:
            predict_fixtures_file(Path(args.file), Path(args.data_root), Path(args.models_dir),
                                  Path(args.clean_dir), refresh_models=args.refresh_models,
                                  odds_source=args.odds,
                                  odds_regions=tuple(v.strip() for v in args.odds_regions.split(",") if v.strip()),
                                  ledger_path=Path(args.ledger) if args.ledger else None)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    if args.command == "evaluate-predictions":
        import pandas as pd

        from .prediction_log import backfill_results, evaluate_ledger

        ledger = Path(args.ledger)
        if not ledger.exists():
            print(f"error: prediction log not found: {ledger} (run fetch+predict / predict-fixtures first)",
                  file=sys.stderr)
            return 2
        # Local season files only update when forced (download skips existing
        # valid files), so refresh the current season before settling.
        from .download import refresh_current_season

        refresh_current_season(DEFAULT_LEAGUES, Path(args.data_root))
        settled_new = backfill_results(ledger, Path(args.data_root))
        print(f"backfilled {settled_new} new result(s) -> {ledger}")
        summary = evaluate_ledger(ledger)
        out_path = Path(args.clean_dir) / "prediction_evaluation.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_path, index=False)
        print(f"evaluation -> {out_path}")
        for r in summary.itertuples():
            def fmt(v):
                return f"{v:.4f}" if pd.notna(v) else "—"
            print(f"  {r.scope:6} {str(r.league):22} tier={r.tier:8} predicted={r.n_predictions} settled={r.n_settled} "
                  f"acc={fmt(r.accuracy)} logloss={fmt(r.logloss)} logloss_model={fmt(r.logloss_model)} "
                  f"rps={fmt(r.rps)} btts_logloss={fmt(r.btts_logloss)}")
        return 0

    if args.command == "serve":
        import uvicorn

        from .web import create_app

        if args.host not in ("127.0.0.1", "localhost", "::1"):
            print(f"warning: binding {args.host} without authentication — local dashboard is intended for localhost only",
                  file=sys.stderr)
        root, clean_dir, data_root, models_dir = _serve_dirs(args.clean_dir, args.data_root, args.models_dir)
        app = create_app(root=root, clean_dir=clean_dir, data_root=data_root, models_dir=models_dir)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    if args.command == "predict":
        div = args.league.upper()
        saved = get_league_model(div, Path(args.data_root), Path(args.models_dir),
                                 ModelConfig(kind=args.model), FeatureConfig(), refresh=args.refresh_models)
        out = predict_fixture(saved.bundle, args.home, args.away, args.date,
                              saved.features_state, saved.ratings, saved.feature_cfg or FeatureConfig())
        out["league"] = div
        out["trained_through"] = saved.trained_through
        notes = []
        if getattr(saved.bundle.config, "kind", None) != args.model:
            notes.append(f"saved model kind={saved.bundle.config.kind!r} differs from requested "
                         f"--model {args.model!r}; use --refresh-models to retrain")
        latest = _latest_played_date(div, Path(args.data_root))
        if latest and saved.trained_through < latest:
            notes.append(f"saved model trained through {saved.trained_through}, newer played data to {latest}; "
                         f"use --refresh-models to retrain")
        if notes:
            out["warnings"] = notes + out.get("warnings", [])
        print(json.dumps({k: (str(v) if hasattr(v, "isoformat") and not isinstance(v, str) else v)
                          for k, v in out.items()}, indent=2, default=str))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
