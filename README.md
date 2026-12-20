# football-predictions

Football match prediction pipeline built on
[football-data.co.uk](https://www.football-data.co.uk/) "odds & results" CSVs
(results, match stats and bookmaker odds). Personal/research use only — see the
source site's terms before any other use.

Refactored and bug-fixed from a single-file legacy script
(`legacy/original_pipeline_20261208.py`).

## Models (per league)

- **1X2** — gradient-boosting classifier + isotonic calibration → P(H)/P(D)/P(A)
- **BTTS** — gradient-boosting classifier + isotonic calibration
- **Total goals** — gradient-boosting regressor (point estimate)
- **Poisson / Dixon–Coles** — per-team attack/defence MLE (+ home advantage,
  low-score correction ρ) → score matrix, from which correct-score,
  double-chance, handicap and extended O/U markets are derived coherently

Features are strictly pre-match: Elo (K=20, home +65, season regression),
last-5 form (points/GF), season points to date, rest days, oriented H2H.
Feature set **v5** (adopted default since 2026-12-18) adds recency-weighted
form (exponential half-life 2 matches over last 10), venue-split form,
shot-quality (SOT/shots ratio), fixture congestion (matches in last 14d),
and season points-per-game — gate-passed vs v2 (`scripts/feature_gate.py`):
pooled log-loss 1.0314 → 1.0288, accuracy 0.4848 → 0.4872 (25,265
out-of-sample predictions; broad-based across leagues).

GBMs are **seed-averaged over 3 seeds** (gate-passed 2026-12-19: log-loss
1.0288 → 1.0270 vs single-seed v5, accuracy drop 0.0008 within tolerance).
Separately measured honest blends (nested walk-forward on saved gate
predictions, `blend_nested_eval.json`): pure GBM 1.0270 → blended headline
≈ **1.010** (−0.017), which is what `blend="inner"` production bundles
serve; per-league blend weights added nothing over a pooled weight.
Venue-split Poisson (fast shrunk-offset estimator) **failed** its gate
(Poisson log-loss 1.0210 → 1.0219) and is not adopted; the slow per-team
MLE variant was abandoned as ~10× too slow.
Bookmaker odds are **not** features in the baseline model; they are used as

Player ratings were tested as feature set v4 (`player_data.py`: prior-season
SofaScore minutes-weighted player ratings per team, centered per league,
feeder-league fallback for promoted teams — leakage-safe by construction).
The walk-forward gate (`scripts/player_feature_eval.py`, v2 vs v4) **rejected**
it twice: 2026-12-15 pooled log-loss 1.0307 → 1.0317 (25,212 preds), and again
2026-12-17 after coverage fixes (name aliases, feeder-league fallbacks,
diff-only encoding; outputs in `clean-data/phase5/`) at 1.0314 → 1.0316
(25,265 preds; accuracy slightly up 0.4848 → 0.4858, real gains in D1/I1
offset by E0/SP1). Neither meets the predeclared adoption rule (log-loss
gain ≥ 0.0015), so v4 remains opt-in (`--feature-set v4`) and the adopted
model stays v2; the coverage fixes are retained as they also improve team
name matching generally.
the benchmark (overround-normalised implied probabilities) and for
post-hoc edge/value columns (`p_model × odds − 1`).

## Quick start

```bash
uv sync
uv run football-predictions download --leagues E0,SP1 --from-season 1314
uv run football-predictions backtest --leagues E0,SP1 --from-season 1314
uv run football-predictions train-models --leagues E0,SP1,D1
uv run football-predictions predict-fixtures --file soccer-data/fixtures.csv
uv run football-predictions predict --league E0 --home "Arsenal" --away "Chelsea" --date 2026-12-20
uv run pytest
```

Outputs land in `clean-data/` (`all_matches.csv`, `features_model.csv`,
`predictions.csv`, `fixture_predictions.csv`) and metrics in
`clean-data/metrics.csv` + `clean-data/metrics_report.md`. Each league is
written to `clean-data/parts/<DIV>_*.csv` as soon as it finishes, and the
final files are assembled from all parts present — re-running `backtest`
for a subset of leagues merges into the existing parts; use `--fresh`
to clear them. `football-predictions finalize` re-assembles without retraining.

Note: football-data's current-season files contain played matches only, so
the backtest's `fixture_predictions.csv` is empty; use the fixture commands
below for upcoming matches.

## Predicting upcoming fixtures (manual CSV)

Maintain your own fixture list at `soccer-data/fixtures.csv` (see
`fixtures.example.csv` at the project root):

```csv
date,league,home,away,time,ah_line
2026-12-20,E0,Arsenal,Chelsea,16:30,-0.5
2027-01-03,D1,Bayern Munich,Borussia Dortmund,,
```

- `league` is a div code (`E0`, `SP1`, …) or a league name (`Premier League`).
- Team names should match football-data's short forms (`Man City`,
  `Tottenham`, `Wolves`); common long forms are auto-aliased with a note,
  and unknown teams are reported with a "did you mean…?" suggestion.
- Workflow: `download` (refresh results/odds) → `train-models` (trains and
  saves `models/<LEAGUE>.joblib`, stamped with the trained-through date) →
  `predict-fixtures` (loads saved models, batch-predicts in seconds to
  `clean-data/fixture_predictions.csv`, warns if newer played data exists).
  `predict-fixtures` auto-trains any missing league model; `--refresh-models`
  forces retraining. Single-fixture `predict` also uses the saved model
  when present.
- Or fetch real fixtures automatically:
  `uv run football-predictions fetch-fixtures --days 7` downloads the next
  7 days into `soccer-data/fixtures.csv` from the Guardian (Premier League,
  Championship, League One, Bundesliga, Serie A, La Liga, Ligue 1) plus FootyStats
  league pages for the remaining modeled leagues (Eredivisie, Primeira
  Liga, Belgian Pro League) — inspect/edit it before predicting.
  `--no-footystats` skips the FootyStats part. The overnight script does
  this by default (`GUARDIAN_FETCH=0` to skip, `FIXTURE_DAYS` to change
  horizon); manual CSVs remain supported as a fallback.
- Optional odds enrichment: with a free
  [The Odds API](https://the-odds-api.com) key in `THE_ODDS_API_KEY`
  (500 credits/mo; one credit per league per fetch), `--odds` on
  `predict-fixtures` adds consensus median/best prices and edge columns
  (`edge_median_*`, `edge_best_*`) matched by date + canonical teams.
  Without a key it warns and predictions are written unpriced. The
  overnight script enables it by default when a key is set (`ODDS_FETCH=0`
  disables it).

## Overnight run (stored long-running pipeline)

`scripts/overnight_run.sh` runs the full pipeline unattended — download
refresh → backtest → train all models → finalize → fetch fixtures →
predict fixtures → settle the prediction ledger → reliability — logging
every step with timings to `logs/overnight-<timestamp>.log`:

- The Guardian fixture fetch retries transient network failures
  (`FETCH_RETRIES`/`FETCH_RETRY_DELAY`); if it still fails, predict-fixtures
  is skipped rather than silently re-predicting a stale fixtures file.
- Odds pricing is on by default whenever `THE_ODDS_API_KEY` is set
  (`ODDS_FETCH=0` to disable).
- The settle step (`SETTLE=0` to disable) backfills results into
  `prediction_log.csv` and writes `clean-data/prediction_evaluation.csv`.
- `UPDATE_SNAPSHOT=1` also refreshes the committed Vercel snapshot files.
- Publishing is automated by `scripts/publish_snapshot.sh`: refresh
  snapshot → refuse if unrelated files are dirty or HEAD is detached →
  run the test suite → commit `snapshot/` + `prediction_log.csv` → push →
  `vercel deploy --prod`. The weekly systemd service runs it as a second
  `ExecStart`, so it only publishes after a fully successful overnight run.
  Manual overrides: `DRY_RUN=1` (print commands), `RUN_TESTS=0` (skip the
  test gate), `FORCE_DEPLOY=1` (deploy even with no snapshot changes).
  Rollback: `git revert` the weekly snapshot commit and redeploy.

```bash
DRY_RUN=1 scripts/overnight_run.sh            # preview exact commands
nohup scripts/overnight_run.sh >/dev/null 2>&1 &   # run overnight, safe to close terminal
FRESH=0 scripts/overnight_run.sh              # resume: only leagues without parts rerun
```

Env overrides: `LEAGUES=E0,SP1`, `FROM_SEASON=1314`, `SKIP_DOWNLOAD=1`,
`CLEAN_DIR=…`, `MODELS_DIR=…`, `FIXTURES_FILE=…`. The backtest writes
per-league parts as it goes, so an interrupted run loses at most the
current league; re-running with `FRESH=0` completes only the missing
leagues and finalizes from all parts present.

**Daily pipeline:** `scripts/daily_run.sh` runs the light chain every day —
download (cached) → finalize → fetch fixtures → predict → settle →
snapshot refresh → publish (same test-gated commit/push/deploy as the
weekly publish). It skips backtest/train, which stay on the weekly cycle.
Scheduled by `daily-predictions.timer` at **09:00 SAST** (`Persistent=true`);
`PUBLISH_SNAPSHOT=0` runs it local-only. The weekly `overnight_run.sh`
remains the model-retraining path (Mondays 02:00).

**Scheduled (systemd user timer):** `football-predictions-weekly.timer`
runs the full overnight pipeline every **Monday 02:00** (`Persistent=true`
— if the machine was off at 02:00, the missed run fires at next boot), with
`ODDS_FETCH=1`/`UPDATE_SNAPSHOT=1` and the API key from `.env`, followed by
the automated publish step above. Failures trigger a desktop
notification via `football-predictions-failure.service`. Runs are
serialised with a shared `flock` (`logs/.automation.lock`); logs older
than 30 days are pruned at startup. Inspect with
`systemctl --user list-timers` / `systemctl --user status football-predictions-weekly.service`;
force a run with `systemctl --user start football-predictions-weekly.service`.

## Web dashboard (local only)

```bash
uv run football-predictions serve        # http://127.0.0.1:8765
```

FastAPI dashboard bound to localhost: upcoming fixtures with probabilities
and odds edges, metrics/reliability page, and single-flight job triggers
(fetch + predict, train models, full overnight run) sharing the automation
lock with the scheduled pipeline. JSON API under `/api/*` mirrors the pages.
No authentication — intended for local use only; don't bind it externally.
"Fetch + predict" anchors its window to the press day: it fetches modeled
games from today (inclusive) for the next 7 days and predicts them, and the
dashboard only displays fixtures dated today or later. Today's games in
competitions without a GBM model (e.g. Europa/Conference League on a
Thursday) are listed under "Today's other games" with hybrid (experimental)
probabilities where both teams have domestic-league ratings in the rating
pool — blended with Odds API market prices where available — and no
probability for teams with no domestic data (Tier C). League One joined the
modeled leagues (E2) on 2026-12-10; the baseline table below remains the
original 9-league walk-forward snapshot.

Every prediction made by Fetch + predict / `predict-fixtures` is recorded
before kickoff in `prediction_log.csv` (project root, deduped, late entries
refused). `uv run football-predictions evaluate-predictions` backfills
actual results (football-data files for modeled leagues, Guardian results
pages for cups/Europe) and prints accuracy/log-loss/RPS per league and tier;
the same summary is on the dashboard metrics page.

## Deployment (Vercel, read-only snapshot)

Production: https://football-predictions-azure.vercel.app ·
Source: https://github.com/fmahlobo/football-predictions

The Vercel deployment (`api/index.py`) serves a committed snapshot of the
dashboard data (`snapshot/`, plus `prediction_log.csv`) with job triggers
disabled — the local machine's weekly pipeline remains the source of truth.
Refresh the snapshot with `scripts/update_vercel_snapshot.sh`, commit, and
redeploy with `vercel deploy --prod`. Note the snapshot goes stale by
design: modeled fixtures are only displayed while their dates are today or
in the future, so redeploy after each weekly run to keep it current.

## Baseline results (walk-forward, 9 leagues, 2013/14–2026/27 to 6 Dec 2026)

43,183 played matches · 21,592 out-of-sample predictions. Overall
(all leagues pooled):

| Market | Model | Log-loss | Accuracy |
|---|---|---|---|
| 1X2 | GBM (calibrated) | 1.175 | 0.483 |
| 1X2 | Poisson/Dixon–Coles | 1.023 | 0.493 |
| 1X2 | Bookmaker (closing avg, benchmark) | 0.973 | 0.533 |
| BTTS | GBM | 0.748 | 0.533 |
| BTTS | Poisson | 0.704 | 0.528 |
| O/U 2.5 | Poisson matrix | 0.695 | 0.543 |
| O/U 2.5 | Bookmaker benchmark | 0.673 | — |

Total-goals MAE: Poisson 1.326 vs regressor 1.349. Correct-score top-1 hit
rate 0.122. Naive value strategy (edge > 5% vs best closing price, flat
stakes, multiple selections per match allowed): yield −3.6% — the GBM
probabilities are not sharp enough to beat closing prices; treat as a
diagnostic, not a strategy.

### Phase 5 — adopted improvements (see `clean-data/phase5/comparison.md`)

Experiments were run walk-forward against the baseline above; adopted
changes are now the defaults (`--calibration sigmoid --feature-set v2
--blend inner --no-blend-btts --poisson-half-life-days 730`):

| Metric (pooled) | Phase 3 baseline | Adopted |
|---|---|---|
| 1X2 log-loss | 1.175 | **1.004** |
| 1X2 RPS | 0.429 | **0.413** |
| 1X2 accuracy | 0.483 | **0.504** |
| BTTS log-loss | 0.748 | **0.690** |
| O/U 2.5 log-loss (Poisson) | 0.695 | **0.688** |
| Total-goals MAE (Poisson) | 1.326 | **1.320** |

What was adopted and why: sigmoid calibration beat isotonic/none in all
9 leagues; inner-validated GBM+Poisson blending adopted for 1X2 only
(BTTS blending hurt); shots-on-target features (v2) improved 1X2 in all
9 leagues; Poisson recency weighting (730-day half-life) improved the
fair-subset comparison 8/9 leagues. Not attempted: stacking (needs nested
out-of-fold λ generation) and per-league Elo tuning — both recorded as
future work. The closing-market benchmark (log-loss 0.973) still leads,
as expected without odds/team-news inputs.

> Research tooling, not betting advice. No odds are offered; edge/ROI columns
> are backtest diagnostics on historical prices only.
