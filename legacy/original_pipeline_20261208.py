"""
Football Match Prediction Pipeline
==================================
End-to-end pipeline for predicting football match outcomes from historical data.

Models trained per league:
    1. 1X2         GBM classifier + isotonic calibration
    2. BTTS        GBM classifier + isotonic calibration (binary)
    3. Total Goals GBM regressor (point estimate)
    4. Poisson     Structural per-team attack/defence model (for over/under)

Outputs from a prediction:
    - 1X2:   P(Home) / P(Draw) / P(Away) + pick
    - BTTS:  P(both teams score) + pick
    - TG:    Expected total goals + Over/Under 1.5 / 2.5 / 3.5 probabilities

Assumes:
    soccer-data/<league>/<season>.csv   (football-data.co.uk headers)

Creates in clean-data/:
    all_matches.csv
    features_model.csv
    predictions.csv
    fixture_predictions.csv
"""

# ============================================================
# IMPORTS
# ============================================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import poisson
from scipy.optimize import minimize

from sklearn.ensemble import (GradientBoostingClassifier,
                              GradientBoostingRegressor)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, log_loss, brier_score_loss,
                             mean_absolute_error, mean_squared_error)

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 200)


# ============================================================
# CONFIG
# ============================================================
RAW             = Path("soccer-data")
CLEAN           = Path("clean-data")
MERGED_OUT      = CLEAN / "all_matches.csv"
FEATURES_OUT    = CLEAN / "features_model.csv"
PREDICTIONS_OUT = CLEAN / "predictions.csv"

RENAME = {
    "Date": "date", "HomeTeam": "homeTeam", "AwayTeam": "awayTeam",
    "FTHG": "fullTimeHomeGoals", "FTAG": "fullTimeAwayGoals", "FTR": "fullTimeResult",
    "HTHG": "halfTimeHomeGoals", "HTAG": "halfTimeAwayGoals", "HTR": "halfTimeResult",
    "Referee": "referee", "HS": "homeShots", "AS": "awayShots",
    "HST": "homeShotsOnTarget", "AST": "awayShotsOnTarget",
    "HF": "homeFouls", "AF": "awayFouls", "HC": "homeCorners", "AC": "awayCorners",
    "HY": "homeYellowCards", "AY": "awayYellowCards",
    "HR": "homeRedCards", "AR": "awayRedCards",
}

FEATURES = [
    "homeElo", "awayElo", "eloDiff",
    "homeFormPoints", "awayFormPoints", "homeFormGF", "awayFormGF",
    "homeSeasonPoints", "awaySeasonPoints", "pointsDiff",
    "homeRestDays", "awayRestDays",
    "h2hCount", "homeWins_h2h", "awayWins_h2h", "draws_h2h",
]

LEAGUE   = "EPL"
OU_LINES = [1.5, 2.5, 3.5]


# ============================================================
# HELPERS
# ============================================================
def poisson_over_prob(lam, line):
    """P(total > line) for Poisson(lam). `line` is a half-integer like 2.5."""
    return 1 - poisson.cdf(int(np.floor(line)), max(lam, 0.1))


# ============================================================
# 1. DATA UNDERSTANDING
# ============================================================
folders = sorted(p for p in RAW.iterdir() if p.is_dir())
files   = sorted(RAW.glob("*/*.csv"))

print(f"{len(folders)} folders, {len(files)} files")
for folder in folders:
    print(f"  {folder.name:20} {len(list(folder.glob('*.csv')))} files")


# ============================================================
# 2. DATA PREPARATION
# ============================================================
# 2.1 Rename headers and write cleaned copies (single league only)
for src in files:
    if src.parent.name != LEAGUE:
        continue
    df = pd.read_csv(src).rename(columns=RENAME)
    dst = CLEAN / src.relative_to(RAW)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
print(f"\nWrote cleaned files for {LEAGUE} to {CLEAN}")

# 2.2 Load every cleaned CSV, tag with source, concatenate
clean_files = sorted(CLEAN.glob("*/*.csv"))
frames = []
for f in clean_files:
    df = pd.read_csv(f)
    df["sourceFolder"] = f.parent.name
    df["sourceFile"]   = f.name
    frames.append(df)
data = pd.concat(frames, ignore_index=True)

# 2.3 Filter to target league
data = data[data["sourceFolder"] == LEAGUE].reset_index(drop=True)
print(f"Merged {LEAGUE}: {data.shape}")

# 2.4 Clean
data["date"] = pd.to_datetime(data["date"], errors="coerce")
data = data.dropna(axis=1, how="all").drop_duplicates()
for c in data.select_dtypes("object"):
    data[c] = data[c].str.strip()

# 2.5 Validate
assert data["date"].notna().all(),                         "bad dates"
assert data["fullTimeResult"].isin(["H", "D", "A"]).all(), "bad results"
assert (data["fullTimeHomeGoals"] >= 0).all()
assert (data["fullTimeAwayGoals"] >= 0).all()
print("Assertions passed")

data.to_csv(MERGED_OUT, index=False)


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================
def compute_elo(df, k=20, home_adv=65, start=1500):
    """Sequential Elo. Returns (df with Elo columns, final ratings dict)."""
    ratings = {}
    home_elo, away_elo, home_post, away_post = [], [], [], []

    def expected(ra, rb):
        return 1 / (1 + 10 ** ((rb - ra) / 400))

    for r in df.itertuples():
        h, a = r.homeTeam, r.awayTeam
        rh, ra = ratings.get(h, start), ratings.get(a, start)
        eh = expected(rh + home_adv, ra); ea = 1 - eh
        sh = 1 if r.fullTimeResult == "H" else 0.5 if r.fullTimeResult == "D" else 0
        sa = 1 - sh
        home_elo.append(rh); away_elo.append(ra)
        ratings[h] = rh + k * (sh - eh)
        ratings[a] = ra + k * (sa - ea)
        home_post.append(ratings[h]); away_post.append(ratings[a])

    df = df.copy()
    df["homeElo"]     = home_elo
    df["awayElo"]     = away_elo
    df["homeEloPost"] = home_post
    df["awayEloPost"] = away_post
    df["eloDiff"]     = df["homeElo"] - df["awayElo"]
    return df, ratings


def add_form(df, n=5):
    """Rolling n-match form per team, shifted so current match is excluded."""
    df = df.sort_values("date").reset_index(drop=True)
    df["homePoints"] = df["fullTimeResult"].map({"H": 3, "D": 1, "A": 0})
    df["awayPoints"] = df["fullTimeResult"].map({"H": 0, "D": 1, "A": 3})

    home = df[["date", "homeTeam", "homePoints", "fullTimeHomeGoals", "fullTimeAwayGoals"]].rename(
        columns={"homeTeam": "team", "homePoints": "points",
                 "fullTimeHomeGoals": "gf", "fullTimeAwayGoals": "ga"})
    away = df[["date", "awayTeam", "awayPoints", "fullTimeAwayGoals", "fullTimeHomeGoals"]].rename(
        columns={"awayTeam": "team", "awayPoints": "points",
                 "fullTimeAwayGoals": "gf", "fullTimeHomeGoals": "ga"})
    long = pd.concat([home, away], ignore_index=True).sort_values("date").reset_index(drop=True)

    for col, new in [("points", "formPoints"), ("gf", "formGF"), ("ga", "formGA")]:
        long[new] = (long.groupby("team")[col]
                         .transform(lambda s: s.shift().rolling(n, min_periods=1).mean()))

    long["matchIdx"] = long.groupby("team").cumcount()
    form = long[["team", "matchIdx", "formPoints", "formGF", "formGA"]]

    df = df.reset_index(drop=True)
    df["matchIdx"] = df.groupby("homeTeam").cumcount()
    df = df.merge(form, left_on=["homeTeam", "matchIdx"],
                  right_on=["team", "matchIdx"], how="left") \
           .rename(columns={"formPoints": "homeFormPoints",
                            "formGF": "homeFormGF", "formGA": "homeFormGA"}).drop(columns="team")
    df["matchIdx"] = df.groupby("awayTeam").cumcount()
    df = df.merge(form, left_on=["awayTeam", "matchIdx"],
                  right_on=["team", "matchIdx"], how="left") \
           .rename(columns={"formPoints": "awayFormPoints",
                            "formGF": "awayFormGF", "formGA": "awayFormGA"}) \
           .drop(columns=["team", "matchIdx"])
    return df


def add_season_points(df):
    """Cumulative league points per team in current season, before match."""
    df = df.sort_values("date").copy()
    df["season"] = df["sourceFile"].str.extract(r"(\d{4})")
    df["homePoints"] = df["fullTimeResult"].map({"H": 3, "D": 1, "A": 0})
    df["awayPoints"] = df["fullTimeResult"].map({"H": 0, "D": 1, "A": 3})

    home = df[["season", "date", "homeTeam", "homePoints"]].rename(
        columns={"homeTeam": "team", "homePoints": "points"})
    away = df[["season", "date", "awayTeam", "awayPoints"]].rename(
        columns={"awayTeam": "team", "awayPoints": "points"})
    long = pd.concat([home, away], ignore_index=True).sort_values(["season", "date"]).reset_index(drop=True)

    long["matchIdx"] = long.groupby(["season", "team"]).cumcount()
    long["cumPoints"] = (long.groupby(["season", "team"])["points"]
                            .transform(lambda s: s.shift().cumsum()))
    cum = long[["team", "season", "matchIdx", "cumPoints"]]

    df = df.reset_index(drop=True)
    df["matchIdx"] = df.groupby(["season", "homeTeam"]).cumcount()
    df = df.merge(cum, left_on=["homeTeam", "season", "matchIdx"],
                  right_on=["team", "season", "matchIdx"], how="left") \
           .rename(columns={"cumPoints": "homeSeasonPoints"}).drop(columns="team")
    df["matchIdx"] = df.groupby(["season", "awayTeam"]).cumcount()
    df = df.merge(cum, left_on=["awayTeam", "season", "matchIdx"],
                  right_on=["team", "season", "matchIdx"], how="left") \
           .rename(columns={"cumPoints": "awaySeasonPoints"}).drop(columns=["team", "matchIdx"])
    df["pointsDiff"] = df["homeSeasonPoints"] - df["awaySeasonPoints"]
    return df


def add_h2h(df):
    """Prior head-to-head history between each pair of teams."""
    df = df.sort_values("date").reset_index(drop=True)
    df["pair"] = df.apply(lambda r: tuple(sorted([r.homeTeam, r.awayTeam])), axis=1)
    df["h2hCount"]     = df.groupby("pair").cumcount()
    df["homeWins_h2h"] = df.groupby("pair")["fullTimeResult"].transform(lambda s: (s == "H").shift().cumsum())
    df["awayWins_h2h"] = df.groupby("pair")["fullTimeResult"].transform(lambda s: (s == "A").shift().cumsum())
    df["draws_h2h"]    = df.groupby("pair")["fullTimeResult"].transform(lambda s: (s == "D").shift().cumsum())
    return df


def add_targets(df):
    """BTTS binary target and total goals integer target."""
    df = df.copy()
    df["btts"]       = ((df["fullTimeHomeGoals"] > 0) & (df["fullTimeAwayGoals"] > 0)).astype(int)
    df["totalGoals"] = df["fullTimeHomeGoals"] + df["fullTimeAwayGoals"]
    return df


def build_features(df, elo_k=20, home_adv=65, form_n=5):
    df = df.sort_values("date").reset_index(drop=True)
    df, ratings = compute_elo(df, k=elo_k, home_adv=home_adv)
    df = add_form(df, n=form_n)
    df = add_season_points(df)
    df = add_h2h(df)
    df = add_targets(df)
    df["homeRestDays"] = (df["date"] - df.groupby("homeTeam")["date"].shift(1)).dt.days
    df["awayRestDays"] = (df["date"] - df.groupby("awayTeam")["date"].shift(1)).dt.days
    return df, ratings


print("\nBuilding features...")
features, ratings = build_features(data)
all_ratings = {LEAGUE: ratings}
print(f"{LEAGUE}: {len(features)} matches, {len(ratings)} teams")
print(f"BTTS rate      : {features['btts'].mean():.3f}")
print(f"Avg total goals: {features['totalGoals'].mean():.3f}")
print(f"Data range     : {features['date'].min().date()}  →  {features['date'].max().date()}")
features.to_csv(FEATURES_OUT, index=False)


# ============================================================
# 4. POISSON MODEL (per-team attack/defence + home advantage)
# ============================================================
def fit_poisson(df):
    """MLE fit of attack/defence per team + single home-advantage term."""
    teams = sorted(set(df.homeTeam) | set(df.awayTeam))
    idx   = {t: i for i, t in enumerate(teams)}
    n     = len(teams)

    hi = df.homeTeam.map(idx).values
    ai = df.awayTeam.map(idx).values
    gh = df.fullTimeHomeGoals.values
    ga = df.fullTimeAwayGoals.values

    def nll(p):
        att = np.concatenate([p[:n], [-p[:n].mean()]])
        dfn = np.concatenate([p[n:2*n], [-p[n:2*n].mean()]])
        home = p[2*n]
        lh = np.exp(att[hi] + dfn[ai] + home)
        la = np.exp(att[ai] + dfn[hi])
        return -(poisson.logpmf(gh, lh).sum() + poisson.logpmf(ga, la).sum())

    p0  = np.concatenate([np.zeros(n), np.zeros(n), [0.2]])
    res = minimize(nll, p0, method="L-BFGS-B")
    return dict(zip(teams, zip(res.x[:n], res.x[n:2*n]))), res.x[2*n]


def poisson_lambdas(params, home_adv, home_team, away_team):
    """Expected goals per side for a fixture."""
    att_h, dfn_h = params[home_team]
    att_a, dfn_a = params[away_team]
    return (np.exp(att_h + dfn_a + home_adv),
            np.exp(att_a + dfn_h))


# ============================================================
# 5. MODELING (1X2, BTTS, Total goals regressor)
# ============================================================
print("\n--- 5. Modeling ---")

X = features[FEATURES].fillna(0)
y_1x2  = features["fullTimeResult"].map({"H": 0, "D": 1, "A": 2})
y_btts = features["btts"]
y_tg   = features["totalGoals"]

cutoff     = features["date"].quantile(0.8)
train_mask = features["date"] <= cutoff
test_mask  = ~train_mask

cut2     = features.loc[train_mask, "date"].quantile(0.8)
fit_mask = (features["date"] <= cutoff) & (features["date"] <= cut2)
cal_mask = (features["date"] <= cutoff) & (features["date"] >  cut2)

print(f"Train {train_mask.sum()}   Test {test_mask.sum()}")

# --- 1X2 ---
gbm_1x2 = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05)
gbm_1x2.fit(X[fit_mask], y_1x2[fit_mask])
cal_1x2 = CalibratedClassifierCV(gbm_1x2, method="isotonic", cv=3)
cal_1x2.fit(X[cal_mask], y_1x2[cal_mask])
probs_1x2  = cal_1x2.predict_proba(X[test_mask])
y_1x2_test = y_1x2[test_mask].values

print(f"\n[1X2]  Accuracy: {accuracy_score(y_1x2_test, probs_1x2.argmax(1)):.4f}  "
      f"LogLoss: {log_loss(y_1x2_test, probs_1x2):.4f}")

# --- BTTS ---
gbm_btts = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05)
gbm_btts.fit(X[fit_mask], y_btts[fit_mask])
cal_btts = CalibratedClassifierCV(gbm_btts, method="isotonic", cv=3)
cal_btts.fit(X[cal_mask], y_btts[cal_mask])
probs_btts  = cal_btts.predict_proba(X[test_mask])[:, 1]
y_btts_test = y_btts[test_mask].values

print(f"[BTTS] Accuracy: {accuracy_score(y_btts_test, (probs_btts > 0.5).astype(int)):.4f}  "
      f"LogLoss: {log_loss(y_btts_test, probs_btts):.4f}  "
      f"Brier: {brier_score_loss(y_btts_test, probs_btts):.4f}")

# --- Total goals regressor ---
gbr_tg = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05)
gbr_tg.fit(X[fit_mask], y_tg[fit_mask])
tg_reg    = gbr_tg.predict(X[test_mask])
y_tg_test = y_tg[test_mask].values

print(f"[TG reg] MAE: {mean_absolute_error(y_tg_test, tg_reg):.3f}  "
      f"RMSE: {np.sqrt(mean_squared_error(y_tg_test, tg_reg)):.3f}")

# --- Poisson model fitted on train ---
poisson_params, poisson_home_adv = fit_poisson(features[train_mask].copy())
print(f"[Poisson] home_adv={poisson_home_adv:.3f}")

test_eval = features[test_mask].reset_index(drop=True)
tg_pois = np.array([
    sum(poisson_lambdas(poisson_params, poisson_home_adv, r.homeTeam, r.awayTeam))
    if r.homeTeam in poisson_params and r.awayTeam in poisson_params
    else float(features.loc[train_mask, "totalGoals"].mean())
    for r in test_eval.itertuples()
])
y_tg_test_full = test_eval["totalGoals"].values

print(f"[TG pois] MAE: {mean_absolute_error(y_tg_test_full, tg_pois):.3f}  "
      f"RMSE: {np.sqrt(mean_squared_error(y_tg_test_full, tg_pois)):.3f}")

reg_mae  = mean_absolute_error(y_tg_test_full, tg_reg)
pois_mae = mean_absolute_error(y_tg_test_full, tg_pois)
USE_POISSON_FOR_OU = pois_mae <= reg_mae
print(f"→ using {'Poisson' if USE_POISSON_FOR_OU else 'regressor'} for O/U")


# ============================================================
# 6. BACKTESTING (walk-forward, guarded)
# ============================================================
print("\n--- 6. Backtesting ---")

def walk_forward(features, start_frac=0.5, step=500):
    n     = len(features)
    start = int(n * start_frac)
    p_1x2, p_btts, p_tg_reg, p_tg_pois, all_idx = [], [], [], [], []
    last_params, last_home_adv = None, None
    fails = 0
    i = start

    while i < n:
        j = min(i + step, n)
        train = features.iloc[:i]
        test  = features.iloc[i:j]

        cut2   = train["date"].quantile(0.8)
        tr_fit = train["date"] <= cut2
        tr_cal = train["date"] >  cut2

        X_fit = train.loc[tr_fit, FEATURES].fillna(0)
        X_cal = train.loc[tr_cal, FEATURES].fillna(0)
        X_te  = test[FEATURES].fillna(0)

        # 1X2
        g1 = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05)
        g1.fit(X_fit, train.loc[tr_fit, "y_1x2"])
        c1 = CalibratedClassifierCV(g1, method="isotonic", cv=3)
        c1.fit(X_cal, train.loc[tr_cal, "y_1x2"])
        p_1x2.append(c1.predict_proba(X_te))

        # BTTS
        gb = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05)
        gb.fit(X_fit, train.loc[tr_fit, "btts"])
        cb = CalibratedClassifierCV(gb, method="isotonic", cv=3)
        cb.fit(X_cal, train.loc[tr_cal, "btts"])
        p_btts.append(cb.predict_proba(X_te)[:, 1])

        # TG regressor
        gr = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05)
        gr.fit(X_fit, train.loc[tr_fit, "totalGoals"])
        p_tg_reg.append(gr.predict(X_te))

        # TG Poisson (guarded)
        try:
            params, home_adv = fit_poisson(train.copy())
            last_params, last_home_adv = params, home_adv
        except Exception as e:
            fails += 1
            print(f"  Poisson fit failed at fold i={i}: {e}")
            params, home_adv = (last_params, last_home_adv) if last_params else (None, None)

        if params is not None:
            lam_totals = []
            for r in test.itertuples():
                if r.homeTeam in params and r.awayTeam in params:
                    lh, la = poisson_lambdas(params, home_adv, r.homeTeam, r.awayTeam)
                    lam_totals.append(lh + la)
                else:
                    lam_totals.append(float(train["totalGoals"].mean()))
            p_tg_pois.append(np.array(lam_totals))
        else:
            p_tg_pois.append(np.full(len(test), float(train["totalGoals"].mean())))

        all_idx.extend(test.index.tolist())
        i = j

    if fails:
        print(f"  {fails} Poisson fit failures (used previous fold's params)")
    return (np.vstack(p_1x2),
            np.concatenate(p_btts),
            np.concatenate(p_tg_reg),
            np.concatenate(p_tg_pois),
            np.array(all_idx))


features["y_1x2"] = features["fullTimeResult"].map({"H": 0, "D": 1, "A": 2})

print("Running walk-forward...")
probs_1x2, probs_btts, tg_reg, tg_pois, idx = walk_forward(features, start_frac=0.5, step=500)
print(f"Done. {len(idx)} predictions")

y_1x2_true  = features.loc[idx, "y_1x2"].values
y_btts_true = features.loc[idx, "btts"].values
y_tg_true   = features.loc[idx, "totalGoals"].values

print(f"\n[1X2]     Acc {accuracy_score(y_1x2_true, probs_1x2.argmax(1)):.4f}  "
      f"LL {log_loss(y_1x2_true, probs_1x2):.4f}")
print(f"[BTTS]    Acc {accuracy_score(y_btts_true, (probs_btts > 0.5).astype(int)):.4f}  "
      f"LL {log_loss(y_btts_true, probs_btts):.4f}  Brier {brier_score_loss(y_btts_true, probs_btts):.4f}")
print(f"[TG reg]  MAE {mean_absolute_error(y_tg_true, tg_reg):.3f}  "
      f"RMSE {np.sqrt(mean_squared_error(y_tg_true, tg_reg)):.3f}")
print(f"[TG pois] MAE {mean_absolute_error(y_tg_true, tg_pois):.3f}  "
      f"RMSE {np.sqrt(mean_squared_error(y_tg_true, tg_pois)):.3f}")

for line in OU_LINES:
    p_reg  = np.array([poisson_over_prob(l, line) for l in tg_reg])
    p_pois = np.array([poisson_over_prob(l, line) for l in tg_pois])
    y_over = (y_tg_true > line).astype(int)
    print(f"\nOver {line}:")
    print(f"  reg:  acc {accuracy_score(y_over, (p_reg>0.5).astype(int)):.4f}  "
          f"ll {log_loss(y_over, p_reg):.4f}  brier {brier_score_loss(y_over, p_reg):.4f}")
    print(f"  pois: acc {accuracy_score(y_over, (p_pois>0.5).astype(int)):.4f}  "
          f"ll {log_loss(y_over, p_pois):.4f}  brier {brier_score_loss(y_over, p_pois):.4f}")


# ------------------------------------------------------------
# 6.1 Prediction table (all markets)
# ------------------------------------------------------------
tg_for_ou = tg_pois if USE_POISSON_FOR_OU else tg_reg

pred_df = features.loc[idx, ["date", "sourceFolder", "homeTeam", "awayTeam",
                              "fullTimeHomeGoals", "fullTimeAwayGoals", "fullTimeResult"]].copy()

# 1X2
pred_df["pH"]          = probs_1x2[:, 0]
pred_df["pD"]          = probs_1x2[:, 1]
pred_df["pA"]          = probs_1x2[:, 2]
pred_df["pred_1x2"]    = np.array(["H", "D", "A"])[probs_1x2.argmax(1)]
pred_df["correct_1x2"] = pred_df["pred_1x2"] == pred_df["fullTimeResult"]
pred_df["conf_1x2"]    = probs_1x2.max(1)

# BTTS
pred_df["p_btts"]       = probs_btts
pred_df["pred_btts"]    = np.where(probs_btts > 0.5, "BTTS", "No BTTS")
pred_df["btts_actual"]  = np.where(
    (pred_df["fullTimeHomeGoals"] > 0) & (pred_df["fullTimeAwayGoals"] > 0),
    "BTTS", "No BTTS")
pred_df["correct_btts"] = pred_df["pred_btts"] == pred_df["btts_actual"]

# TG
pred_df["tg_reg"]       = tg_reg
pred_df["tg_poisson"]   = tg_pois
pred_df["total_actual"] = pred_df["fullTimeHomeGoals"] + pred_df["fullTimeAwayGoals"]

for line in OU_LINES:
    pred_df[f"p_over{line}"]    = [poisson_over_prob(l, line) for l in tg_for_ou]
    pred_df[f"pred_over{line}"] = np.where(pred_df[f"p_over{line}"] > 0.5,
                                            f"Over {line}", f"Under {line}")
    pred_df[f"correct_over{line}"] = (
        pred_df[f"pred_over{line}"] ==
        np.where(pred_df["total_actual"] > line, f"Over {line}", f"Under {line}")
    )

pred_df = pred_df.sort_values("date").reset_index(drop=True)

print(f"\n1X2  hit : {pred_df['correct_1x2'].mean():.4f}")
print(f"BTTS hit : {pred_df['correct_btts'].mean():.4f}")
print(f"O2.5 hit : {pred_df['correct_over2.5'].mean():.4f}")

pred_df[["date", "homeTeam", "awayTeam",
         "fullTimeHomeGoals", "fullTimeAwayGoals",
         "pred_1x2", "conf_1x2", "correct_1x2",
         "p_btts", "pred_btts", "correct_btts",
         "tg_poisson", "pred_over2.5", "correct_over2.5"]].tail(20)

pred_df.to_csv(PREDICTIONS_OUT, index=False)


# ============================================================
# 7. FUTURE MATCH PREDICTION
# ============================================================
def build_fixture_features(home_team, away_team, match_date, league, features, ratings):
    """Construct one feature row for an upcoming fixture from the latest team state."""
    match_date = pd.Timestamp(match_date)

    def last_value(team, col_home, col_away):
        h = features[features["homeTeam"] == team][["date", col_home]].rename(columns={col_home: "v"})
        a = features[features["awayTeam"] == team][["date", col_away]].rename(columns={col_away: "v"})
        both = pd.concat([h, a]).sort_values("date")
        return both["v"].iloc[-1] if len(both) else 0.0

    def last_date(team):
        h = features[features["homeTeam"] == team][["date"]]
        a = features[features["awayTeam"] == team][["date"]]
        both = pd.concat([h, a]).sort_values("date")
        return both["date"].iloc[-1] if len(both) else None

    home_elo = ratings[league].get(home_team, 1500)
    away_elo = ratings[league].get(away_team, 1500)
    home_form   = last_value(home_team, "homeFormPoints", "awayFormPoints")
    away_form   = last_value(away_team, "homeFormPoints", "awayFormPoints")
    home_formgf = last_value(home_team, "homeFormGF", "awayFormGF")
    away_formgf = last_value(away_team, "awayFormGF", "homeFormGF")
    home_pts    = last_value(home_team, "homeSeasonPoints", "awaySeasonPoints")
    away_pts    = last_value(away_team, "homeSeasonPoints", "awaySeasonPoints")

    hd = last_date(home_team); ad = last_date(away_team)
    home_rest = min(max((match_date - hd).days if hd is not None else 7, 0), 14)
    away_rest = min(max((match_date - ad).days if ad is not None else 7, 0), 14)

    pair = tuple(sorted([home_team, away_team]))
    h2h = features[
        features.apply(lambda r: tuple(sorted([r.homeTeam, r.awayTeam])) == pair, axis=1)
    ]

    return pd.DataFrame([{
        "homeElo": home_elo, "awayElo": away_elo, "eloDiff": home_elo - away_elo,
        "homeFormPoints": home_form, "awayFormPoints": away_form,
        "homeFormGF": home_formgf, "awayFormGF": away_formgf,
        "homeSeasonPoints": home_pts, "awaySeasonPoints": away_pts,
        "pointsDiff": home_pts - away_pts,
        "homeRestDays": home_rest, "awayRestDays": away_rest,
        "h2hCount": len(h2h),
        "homeWins_h2h": (h2h["fullTimeResult"] == "H").sum(),
        "awayWins_h2h": (h2h["fullTimeResult"] == "A").sum(),
        "draws_h2h":    (h2h["fullTimeResult"] == "D").sum(),
    }])[FEATURES]


def predict_fixture(home_team, away_team, match_date, league,
                     model_1x2, model_btts, model_tg,
                     poisson_params, poisson_home_adv,
                     features, ratings):
    """Predict all markets for a single unplayed fixture."""
    X_new = build_fixture_features(home_team, away_team, match_date, league, features, ratings)
    p1  = model_1x2.predict_proba(X_new)[0]
    pb  = model_btts.predict_proba(X_new)[0][1]
    tgr = float(model_tg.predict(X_new)[0])

    if home_team in poisson_params and away_team in poisson_params:
        lh, la = poisson_lambdas(poisson_params, poisson_home_adv, home_team, away_team)
        tgp = lh + la
    else:
        tgp = float(features["totalGoals"].mean())

    tg = tgp if USE_POISSON_FOR_OU else tgr

    out = {
        "date": pd.Timestamp(match_date), "league": league,
        "home": home_team, "away": away_team,
        "pH": p1[0], "pD": p1[1], "pA": p1[2],
        "pred_1x2": ["H", "D", "A"][p1.argmax()],
        "p_btts": pb,
        "pred_btts": "BTTS" if pb > 0.5 else "No BTTS",
        "tg_reg": tgr,
        "tg_poisson": tgp,
        "pred_totalGoals": tg,
    }
    for line in OU_LINES:
        p_o = poisson_over_prob(tg, line)
        out[f"p_over{line}"]    = p_o
        out[f"pred_over{line}"] = f"Over {line}" if p_o > 0.5 else f"Under {line}"
    return out


# ---- Edit the fixtures you want to predict ----
FIXTURES = [
    ("Man City", "Chelsea", "2026-10-20", LEAGUE),
]

rows = [predict_fixture(h, a, d, l,
                         cal_1x2, cal_btts, gbr_tg,
                         poisson_params, poisson_home_adv,
                         features, all_ratings)
        for h, a, d, l in FIXTURES]
preds = pd.DataFrame(rows)

preds[["date", "league", "home", "away",
       "pH", "pD", "pA", "pred_1x2",
       "p_btts", "pred_btts",
       "pred_totalGoals", "pred_over2.5"]]

preds.to_csv(CLEAN / "fixture_predictions.csv", index=False)
print(f"\nSaved {len(preds)} fixture predictions")

print(f"\nData range  : {features['date'].min().date()}  →  {features['date'].max().date()}")
print(f"Total matches: {len(features)}")
print("\nDone.")