# Graph Report - football-predictions  (2026-12-13)

## Corpus Check
- Corpus is ~37,557 words - fits in a single context window. You may not need a graph.

## Summary
- 624 nodes · 1479 edges · 37 communities (29 shown, 8 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 127 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Feature Engineering
- Model Tuning Experiments
- CLI Commands
- Fixture Ingestion & Team Names
- Configuration & Seasons
- Legacy Pipeline Archived
- Fixture Fetchers
- Deployment Entrypoint & Scripts
- Web Dashboard Tests
- Prediction Ledger
- Multibet Engine
- Dashboard API Payloads
- Web App & Visitor Analytics
- Fetch & Predict Job
- App Routes & Forms
- Dashboard Templates & Pages
- Ledger & Hybrid Tests
- Job Runners
- Job Manager
- Prediction Pipeline Overview
- Corners Experiment Results
- History & Market Filters
- Fixture Sample Data
- Prediction History & Evaluation
- Hybrid & Overnight Automation
- FootyStats Parser
- Vercel Configuration
- Betway Discovery Blocked
- Vercel Snapshot Deployment
- Backtest Archive Builder
- Overnight Run Script
- Snapshot Update Script
- Browser Capture Option
- SignalR Endpoint
- Project Root
- Market Outcome Filter
- Reliability ECE Table

## God Nodes (most connected - your core abstractions)
1. `create_app()` - 48 edges
2. `main()` - 27 edges
3. `predict_fixtures_file()` - 23 edges
4. `ModelConfig` - 22 edges
5. `fit_models()` - 22 edges
6. `build_features()` - 20 edges
7. `fit_poisson()` - 19 edges
8. `_run_fetch_predict()` - 19 edges
9. `FeatureConfig` - 18 edges
10. `build_fixture_features()` - 18 edges

## Surprising Connections (you probably didn't know these)
- `FootyStats API Option` --semantically_similar_to--> `The Odds API Integration`  [INFERRED] [semantically similar]
  docs/betway_feed_discovery.md → README.md
- `main()` --uses--> `FeatureConfig`  [INFERRED]
  scripts/elo_tuning.py → src/football_predictions/features.py
- `main()` --uses--> `FeatureConfig`  [INFERRED]
  scripts/poisson_half_life_eval.py → src/football_predictions/features.py
- `test_model_persistence_roundtrip()` --uses--> `FeatureConfig`  [INFERRED]
  tests/test_pipeline.py → src/football_predictions/features.py
- `test_canonical_bristol_rovers_not_bristol_city()` --calls--> `canonical_team()`  [INFERRED]
  tests/test_prediction_log.py → src/football_predictions/fixture_ingestion.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Dashboard Jinja Templates Sharing Base Layout** — src_football_predictions_templates_base_base_template, src_football_predictions_templates_index_dashboard_template, src_football_predictions_templates_history_history_template, src_football_predictions_templates_metrics_metrics_template, src_football_predictions_templates_multibets_multibets_template [EXTRACTED 1.00]
- **Per-League Prediction Model Suite** — readme_1x2_gbm_model, readme_btts_gbm_model, readme_poisson_dixon_coles_model, readme_pre_match_features, readme_bookmaker_benchmark [EXTRACTED 1.00]
- **Odds Acquisition / Enrichment Options** — readme_the_odds_api_integration, docs_betway_feed_discovery_manual_odds_columns, docs_betway_feed_discovery_footystats_api_option, docs_betway_feed_discovery_browser_capture_option, readme_bookmaker_benchmark [INFERRED 0.75]

## Communities (37 total, 8 thin omitted)

### Community 0 - "Feature Engineering"
Cohesion: 0.05
Nodes (48): build_features(), _expected(), build_fixture_features(), _form_means(), _last_date(), predict_fixture(), _team_history(), add_oof_lambda_features() (+40 more)

### Community 1 - "Model Tuning Experiments"
Cohesion: 0.07
Nodes (22): evaluate(), main(), eval_poisson(), main(), build_ratings(), ensure_pool_data(), hybrid_predictions_for_fixtures(), _load_new_matches() (+14 more)

### Community 2 - "CLI Commands"
Cohesion: 0.11
Nodes (23): _leagues_arg(), main(), _serve_dirs(), download_all(), FeatureConfig, add_odds_columns(), load_league_model(), model_path() (+15 more)

### Community 3 - "Fixture Ingestion & Team Names"
Cohesion: 0.07
Nodes (16): canonical_team(), strip_suffix(), league_code(), load_fixtures_csv(), validate_fixtures(), attach_odds_to_row(), _key_from_env_file(), OddsApiError (+8 more)

### Community 4 - "Configuration & Seasons"
Cohesion: 0.10
Nodes (18): current_season_start_year(), season_code(), season_code_for_date(), season_codes(), season_label(), season_start_year(), load_league(), load_season_file() (+10 more)

### Community 5 - "Legacy Pipeline Archived"
Cohesion: 0.08
Nodes (12): add_form(), add_h2h(), add_season_points(), add_targets(), build_features(), build_fixture_features(), compute_elo(), fit_poisson() (+4 more)

### Community 6 - "Fixture Fetchers"
Cohesion: 0.14
Nodes (14): fetch_fixtures(), fetch_page(), fetch_results_for_date(), filter_today_unmodeled(), page_url(), parse_fixtures_html(), _parse_h2_date(), parse_results_html() (+6 more)

### Community 7 - "Deployment Entrypoint & Scripts"
Cohesion: 0.09
Nodes (8): _StripIndexPrefix, main(), pooled_metrics(), rps(), snapshot_row(), ece_table(), main(), render()

### Community 8 - "Web Dashboard Tests"
Cohesion: 0.12
Nodes (11): client(), _seed(), test_dashboard_shows_ft_score_for_settled_fixture(), test_dashboard_tolerates_unpriced_rows(), test_form_trigger_redirects(), test_job_busy_conflict(), test_job_trigger_runs_and_logs(), test_jobs_disabled_read_only_mode() (+3 more)

### Community 9 - "Prediction Ledger"
Cohesion: 0.18
Nodes (15): _norm(), append_predictions(), backfill_results(), _blank_ledger(), _domestic_index(), evaluate_ledger(), add(), _group_metrics() (+7 more)

### Community 10 - "Multibet Engine"
Cohesion: 0.17
Nodes (11): build_multibets(), candidate_legs(), _combo(), _f(), _poisson_over25(), _row(), test_balanced_respects_market_cap(), test_candidate_legs_one_per_market_per_fixture() (+3 more)

### Community 11 - "Dashboard API Payloads"
Cohesion: 0.18
Nodes (16): api_fixtures(), api_metrics(), api_multibets(), dashboard(), fixtures_payload(), _ledger_actuals(), metrics_page(), metrics_payload() (+8 more)

### Community 12 - "Web App & Visitor Analytics"
Cohesion: 0.16
Nodes (4): api_visitors(), _env_file_value(), _fetch_vercel_json(), visitor_stats()

### Community 13 - "Fetch & Predict Job"
Cohesion: 0.14
Nodes (7): ledger_rows_from_hybrid(), _fetch_window(), predict_fixtures_file(), _run_fetch_predict(), _hybrid_today(), test_fetch_window_anchors_to_press_day(), test_run_fetch_predict_uses_press_day()

### Community 14 - "App Routes & Forms"
Cohesion: 0.23
Nodes (11): create_app(), form_fetch_predict(), form_overnight(), form_settle(), _form_start(), form_train(), post_fetch_predict(), post_overnight() (+3 more)

### Community 15 - "Dashboard Templates & Pages"
Cohesion: 0.18
Nodes (13): Local FastAPI Dashboard, FastAPI, Jinja2, Base Template, Dashboard Navigation (Dashboard/History/Multibets/Metrics/Health), Conditional Vercel Analytics Script, History Template (Past Predictions vs Actual), Settle Results Job Form (+5 more)

### Community 16 - "Ledger & Hybrid Tests"
Cohesion: 0.26
Nodes (7): _ledger_row(), test_append_predictions_dedupes_and_refuses_late(), test_backfill_domestic_results_and_evaluate(), test_hybrid_predictions_df_and_ledger_rows(), test_hybrid_tiers_and_market_blend(), _write_e0_file(), _write_league_file()

### Community 17 - "Job Runners"
Cohesion: 0.18
Nodes (7): _default_runners(), fetch_predict(), settle(), train(), _run_settle(), train_and_save_models(), test_run_settle_refreshes_and_evaluates()

### Community 18 - "Job Manager"
Cohesion: 0.20
Nodes (3): Job, JobBusyError, JobManager

### Community 19 - "Prediction Pipeline Overview"
Cohesion: 0.31
Nodes (9): FootyStats API Option, 1X2 Gradient-Boosting Model, Bookmaker Odds Benchmark, BTTS Gradient-Boosting Model, Football Predictions Pipeline, Poisson / Dixon-Coles Model, Pre-Match Features (Elo, Form, Rest, H2H), The Odds API Integration (+1 more)

### Community 20 - "Corners Experiment Results"
Cohesion: 0.25
Nodes (7): Corner Regressor, Corners Experiment (FEATURES_V3), Feature Set V3, League-Mean Total Corners Baseline, Walk-Forward Backtest, Phase 3 Baseline Snapshot Table, Pooled Walk-Forward Metrics Table

### Community 21 - "History & Market Filters"
Cohesion: 0.22
Nodes (5): api_history(), history_page(), history_payload(), _market_outcome_mask(), _resolve_market()

### Community 22 - "Fixture Sample Data"
Cohesion: 0.33
Nodes (7): Manual Odds Columns Option, Fetch Fixtures (Guardian + FootyStats), FootyStats Sample Fixture, Sparta Rotterdam vs Fortuna Sittard (FootyStats Row), Guardian Fixtures Sample Fixture (2026-12-20), Bundesliga / Serie A / La Liga / WSL / Scottish Premiership / League Two Fixtures 2026-12-20, Premier League Fixtures 2026-12-20

### Community 23 - "Prediction History & Evaluation"
Cohesion: 0.33
Nodes (7): Evaluate Predictions, Prediction Log (prediction_log.csv), Prediction vs Actual Table, Live Prediction Log Metrics, Champions League Results Sample, Guardian Results Sample Fixture, League One / Championship Results Sample

### Community 24 - "Hybrid & Overnight Automation"
Cohesion: 0.33
Nodes (6): Hybrid Predictions for Unmodeled Competitions, Overnight Run Pipeline, Systemd Weekly Timer (Monday 02:00), Dashboard Template (Index), Jobs Panel (Fetch+Predict/Train/Overnight/Settle), Today's Other Games (Hybrid) Section

### Community 26 - "Vercel Configuration"
Cohesion: 0.33
Nodes (5): includeFiles, maxDuration, functions, api/index.py, $schema

### Community 27 - "Betway Discovery Blocked"
Cohesion: 0.40
Nodes (3): BetBook REST Listing, Betway Feed Discovery (Phase A), Betway Nuxt SPA Shell

### Community 28 - "Vercel Snapshot Deployment"
Cohesion: 0.40
Nodes (5): Vercel Read-Only Snapshot Deployment, numpy, pandas, python-multipart, Vercel Read-Only Requirements

### Community 29 - "Backtest Archive Builder"
Cohesion: 0.40
Nodes (3): build_backtest_history(), test_build_backtest_history(), test_history_page_and_api()

## Knowledge Gaps
- **27 isolated node(s):** `football-predictions`, `Systemd Weekly Timer (Monday 02:00)`, `Vercel Read-Only Snapshot Deployment`, `Hybrid Predictions for Unmodeled Competitions`, `Betway Feed Discovery (Phase A)` (+22 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 220 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `create_app()` connect `App Routes & Forms` to `CLI Commands`, `Web Dashboard Tests`, `Prediction Ledger`, `Multibet Engine`, `Dashboard API Payloads`, `Web App & Visitor Analytics`, `Job Runners`, `Job Manager`, `History & Market Filters`?**
  _High betweenness centrality (0.081) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `predict_fixtures_file()` (e.g. with `OddsApiError` and `.fetch_league()`) actually correct?**
  _`predict_fixtures_file()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `football-predictions`, `Systemd Weekly Timer (Monday 02:00)`, `Vercel Read-Only Snapshot Deployment` to the rest of the system?**
  _27 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Feature Engineering` be split into smaller, more focused modules?**
  _Cohesion score 0.050645007166746296 - nodes in this community are weakly interconnected._
- **Why does `predict_fixtures_file()` connect `CLI Commands` to `Feature Engineering`, `Fixture Ingestion & Team Names`, `Fixture Fetchers`, `Prediction Ledger`, `Web App & Visitor Analytics`, `Fetch & Predict Job`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **Should `Model Tuning Experiments` be split into smaller, more focused modules?**
  _Cohesion score 0.06848357791754019 - nodes in this community are weakly interconnected._
- **Why does `fit_poisson()` connect `Feature Engineering` to `Model Tuning Experiments`, `Fixture Fetchers`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._