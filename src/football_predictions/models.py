"""GBM market models with proper temporal calibration, and walk-forward CV."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from .config import CORNERS_LINES, FEATURE_SETS
from .poisson import PoissonModel, fit_poisson, poisson_over_prob
from .markets import double_chance, score_matrix_markets

LABELS_1X2 = ["H", "D", "A"]
STACK_FEATURES = ["pois_lh", "pois_la"]


@dataclass
class ModelConfig:
    kind: str = "hist"  # 'hist' (fast, NaN-aware) or 'gb' (legacy GradientBoosting)
    n_estimators: int = 300
    max_depth: int = 3
    learning_rate: float = 0.05
    random_state: int = 42
    # --- Phase 5 knobs; defaults = adopted config (see clean-data/phase5/comparison.md).
    # Phase 3 baseline config was: isotonic / v1 / no blend / unweighted Poisson. ---
    calibration: str = "sigmoid"   # 'isotonic' | 'sigmoid' | 'none'
    feature_set: str = "v5"        # v5 = v2 + recency/venue/shot-quality/congestion/PPG (gate-passed 2026-12-18)
    blend: str = "inner"           # 'none' | 'inner' (GBM/Poisson weights from inner validation)
    n_seeds: int = 3               # probability-average GBMs over seeds (gate-passed 2026-12-19: +0.0017 log-loss gain)
    blend_btts: bool = False       # Phase 5: BTTS blending hurt OOS log-loss, 1X2 blending adopted
    poisson_half_life_days: float | None = 730.0
    poisson_venue_split: bool = False  # separate home/away Poisson params (gated experiment)
    stacking: bool = False         # add OOF Poisson lambdas as GBM features (Phase 5 stretch)

    @property
    def features(self) -> list[str]:
        base = list(FEATURE_SETS[self.feature_set])
        return base + STACK_FEATURES if self.stacking else base


@dataclass
class ModelBundle:
    clf_1x2: object
    clf_btts: object
    reg_tg: object
    poisson: PoissonModel | None
    medians: pd.Series
    train_mean_tg: float
    config: ModelConfig
    blend_w_1x2: float = 1.0   # weight on GBM (1 - w on Poisson); 1.0 = GBM only
    blend_w_btts: float = 1.0
    reg_corners: object = None  # total-corners regressor (v3 bundles only; getattr guard for old pickles)


class _SeedAveragedClassifier(ClassifierMixin, BaseEstimator):
    """Probability-averaging ensemble over seeds (1X2 + BTTS gate experiments).
    A proper sklearn estimator so CalibratedClassifierCV can wrap it.
    NOTE: config is the constructor param (clonable); members are fitted state."""

    def __init__(self, cfg=None):
        self.cfg = cfg
        self.members = None
        self.classes_ = None

    def fit(self, X, y):
        from dataclasses import replace as _rep

        cfg = self.cfg or ModelConfig()
        self.members = [
            make_classifier(_rep(cfg, random_state=cfg.random_state + s)).fit(X, y)
            for s in range(cfg.n_seeds)
        ]
        self.classes_ = self.members[0].classes_
        return self

    def predict_proba(self, X):
        acc = None
        for m in self.members:
            p = m.predict_proba(X)
            acc = p.copy() if acc is None else acc + p
        return acc / len(self.members)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _fit_classifier_averaged(cfg: ModelConfig, X, y):
    if getattr(cfg, "n_seeds", 1) <= 1:
        return make_classifier(cfg).fit(X, y)
    return _SeedAveragedClassifier(cfg=cfg).fit(X, y)


def make_classifier(cfg: ModelConfig):
    if cfg.kind == "hist":
        return HistGradientBoostingClassifier(
            max_iter=cfg.n_estimators, max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate, random_state=cfg.random_state,
        )
    return GradientBoostingClassifier(
        n_estimators=cfg.n_estimators, max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate, random_state=cfg.random_state,
    )


def make_regressor(cfg: ModelConfig):
    if cfg.kind == "hist":
        return HistGradientBoostingRegressor(
            max_iter=cfg.n_estimators, max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate, random_state=cfg.random_state,
        )
    return GradientBoostingRegressor(
        n_estimators=cfg.n_estimators, max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate, random_state=cfg.random_state,
    )


def _calibrate(base, X_cal: pd.DataFrame, y_cal: pd.Series, method: str = "isotonic"):
    """Calibration of an already-fitted base model on a later slice (Phase 5 Exp 1)."""
    if method == "none":
        return base
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from sklearn.frozen import FrozenEstimator

            cal = CalibratedClassifierCV(FrozenEstimator(base), method=method)
            cal.fit(X_cal, y_cal)
        except Exception:
            cal = CalibratedClassifierCV(base, method=method, cv="prefit")
            cal.fit(X_cal, y_cal)
    return cal


def _select_blend_weights(fit_df: pd.DataFrame, cal_df: pd.DataFrame, cfg: ModelConfig,
                          medians: pd.Series) -> tuple[float, float]:
    """Choose GBM-vs-Poisson blend weights on the inner validation slice only.

    Sub-models are fitted on fit_df alone (uncalibrated GBM raw probabilities),
    so (fit_df -> cal_df) is a clean temporal validation split. Returns
    (w_1x2, w_btts) = weight on the GBM.
    """
    from sklearn.metrics import log_loss as _ll

    feats = cfg.features
    X_fit = fit_df[feats].fillna(medians)
    X_cal = cal_df[feats].fillna(medians)
    grid = [i / 10 for i in range(11)]

    def gbm_probs(clf, X, classes_want):
        p = clf.predict_proba(X)
        out = np.zeros((len(X), len(classes_want)))
        for j, c in enumerate(clf.classes_):
            if c in classes_want:
                out[:, classes_want.index(c)] = p[:, j]
        return out

    try:
        sub_1x2 = _fit_classifier_averaged(cfg, X_fit, fit_df["y_1x2"].astype(int))
        p_g = gbm_probs(sub_1x2, X_cal, [0, 1, 2])
        sub_b = _fit_classifier_averaged(cfg, X_fit, fit_df["btts"].astype(int))
        p_gb = gbm_probs(sub_b, X_cal, [0, 1])[:, 1]
        pois = fit_poisson(fit_df, half_life_days=cfg.poisson_half_life_days, venue_split=cfg.poisson_venue_split)
    except Exception:
        return (1.0, 1.0)

    p_p = np.full((len(cal_df), 3), np.nan)
    p_pb = np.full(len(cal_df), np.nan)
    for i, r in enumerate(cal_df.itertuples()):
        if r.homeTeam in pois.params and r.awayTeam in pois.params:
            m = pois.score_matrix(r.homeTeam, r.awayTeam)
            from .markets import score_matrix_markets as _smm

            d = _smm(m)
            p_p[i] = [d["pH_pois"], d["pD_pois"], d["pA_pois"]]
            p_pb[i] = d["p_btts_pois"]
    ok = ~np.isnan(p_p[:, 0])
    if ok.sum() < 30:
        return (1.0, 1.0)
    y1 = cal_df["y_1x2"].astype(int).to_numpy()[ok]
    best_w, best_ll = 1.0, np.inf
    for w in grid:
        p = np.clip(w * p_g[ok] + (1 - w) * p_p[ok], 1e-15, 1)
        ll = _ll(y1, p, labels=[0, 1, 2])
        if ll < best_ll:
            best_ll, best_w = ll, w
    yb = cal_df["btts"].astype(int).to_numpy()[ok]
    best_wb, best_llb = 1.0, np.inf
    for w in grid:
        pb = np.clip(w * p_gb[ok] + (1 - w) * p_pb[ok], 1e-15, 1 - 1e-15)
        ll = _ll(yb, pb, labels=[0, 1])
        if ll < best_llb:
            best_llb, best_wb = ll, w
    return (float(best_w), float(best_wb))


def _lambdas_for(model: PoissonModel | None, df: pd.DataFrame, fallback: float) -> tuple[np.ndarray, np.ndarray]:
    lh = np.full(len(df), fallback, dtype=float)
    la = np.full(len(df), fallback, dtype=float)
    if model is not None:
        for i, (h, a) in enumerate(zip(df["homeTeam"], df["awayTeam"])):
            if h in model.params and a in model.params:
                lh[i], la[i] = model.lambdas(h, a)
    return lh, la


def add_oof_lambda_features(train: pd.DataFrame, cfg: ModelConfig, step: int = 500,
                            min_frac: float = 0.25) -> pd.DataFrame:
    """Expanding-window out-of-fold Poisson lambdas for every training row.

    Rows before the first inner fit get lambdas from a model fitted on that
    first segment (aggregate team parameters only — no per-row leakage);
    later blocks are strictly predicted from models fitted on prior rows.
    """
    out = train.sort_values("date", kind="stable").reset_index(drop=True).copy()
    n = len(out)
    fallback = float(out["totalGoals"].mean()) / 2.0 if n else 1.0
    lh_all = np.full(n, fallback); la_all = np.full(n, fallback)
    if n < 50:
        out["pois_lh"], out["pois_la"] = lh_all, la_all
        return out
    start = max(50, min(int(n * min_frac), n - 1))

    def safe_fit(df_slice):
        try:
            return fit_poisson(df_slice, half_life_days=cfg.poisson_half_life_days, venue_split=cfg.poisson_venue_split)
        except Exception:
            return None

    prev = safe_fit(out.iloc[:start])
    if prev is not None:
        lh_all[:start], la_all[:start] = _lambdas_for(prev, out.iloc[:start], fallback)
    i = start
    while i < n:
        j = min(i + step, n)
        model = prev if i == start else (safe_fit(out.iloc[:i]) or prev)
        if model is not None:
            lh_all[i:j], la_all[i:j] = _lambdas_for(model, out.iloc[i:j], fallback)
            prev = model
        i = j
    out["pois_lh"], out["pois_la"] = lh_all, la_all
    return out


def fit_models(train: pd.DataFrame, cfg: ModelConfig = ModelConfig(),
               poisson_model: PoissonModel | None = None) -> ModelBundle:
    """Temporal split inside train: earliest 80% fits, latest 20% calibrates."""
    if len(train) < 100:
        raise ValueError(f"not enough training rows: {len(train)}")
    if cfg.stacking:
        train = add_oof_lambda_features(train, cfg)
    cut = train["date"].quantile(0.8)
    fit_df = train[train["date"] <= cut]
    cal_df = train[train["date"] > cut]
    if len(cal_df) < 20:  # pathological small slice: calibrate on the tail of fit_df
        cal_df = fit_df.tail(max(20, len(fit_df) // 5))
        fit_df = fit_df.drop(cal_df.index)

    feats = cfg.features
    medians = fit_df[feats].median()
    X_fit = fit_df[feats].fillna(medians)
    X_cal = cal_df[feats].fillna(medians)

    base_1x2 = _fit_classifier_averaged(cfg, X_fit, fit_df["y_1x2"].astype(int))
    clf_1x2 = _calibrate(base_1x2, X_cal, cal_df["y_1x2"].astype(int), cfg.calibration)

    base_btts = _fit_classifier_averaged(cfg, X_fit, fit_df["btts"].astype(int))
    clf_btts = _calibrate(base_btts, X_cal, cal_df["btts"].astype(int), cfg.calibration)

    reg_tg = make_regressor(cfg).fit(X_fit, fit_df["totalGoals"].astype(float))

    reg_corners = None
    if cfg.feature_set == "v3" and "totalCorners" in fit_df.columns:
        corner_fit = fit_df.dropna(subset=["totalCorners"])
        if len(corner_fit) >= 100:
            reg_corners = make_regressor(cfg).fit(
                corner_fit[feats].fillna(medians), corner_fit["totalCorners"].astype(float))

    if poisson_model is None:
        try:
            poisson_model = fit_poisson(train, half_life_days=cfg.poisson_half_life_days, venue_split=cfg.poisson_venue_split)
        except Exception:
            poisson_model = None

    w_1x2, w_btts = (1.0, 1.0)
    if cfg.blend == "inner" and poisson_model is not None:
        w_1x2, w_btts = _select_blend_weights(fit_df, cal_df, cfg, medians)
        if not cfg.blend_btts:
            w_btts = 1.0

    return ModelBundle(
        clf_1x2=clf_1x2, clf_btts=clf_btts, reg_tg=reg_tg, poisson=poisson_model,
        medians=medians, train_mean_tg=float(train["totalGoals"].mean()), config=cfg,
        blend_w_1x2=w_1x2, blend_w_btts=w_btts, reg_corners=reg_corners,
    )


def _predict_rows(bundle: ModelBundle, X: pd.DataFrame, raw_rows: pd.DataFrame) -> list[dict]:
    feats = bundle.config.features
    X_imp = X.copy()
    if bundle.config.stacking:
        lh, la = _lambdas_for(bundle.poisson, raw_rows, bundle.train_mean_tg / 2.0)
        X_imp["pois_lh"] = lh; X_imp["pois_la"] = la
    for c in feats:
        if c not in X_imp.columns:
            X_imp[c] = np.nan
    X_imp = X_imp[feats].fillna(bundle.medians)

    p_1x2 = bundle.clf_1x2.predict_proba(X_imp)
    # Align 1X2 columns to [H, D, A] = classes [0, 1, 2].
    classes = list(bundle.clf_1x2.classes_)
    aligned = np.zeros((len(X_imp), 3))
    for j, cls in enumerate(classes):
        aligned[:, int(cls)] = p_1x2[:, j]
    p_btts = bundle.clf_btts.predict_proba(X_imp)
    btts_col = list(bundle.clf_btts.classes_).index(1) if 1 in list(bundle.clf_btts.classes_) else 1
    p_btts_pos = p_btts[:, btts_col]
    tg_reg = bundle.reg_tg.predict(X_imp)
    corners_reg = None
    if getattr(bundle, "reg_corners", None) is not None:
        corners_reg = bundle.reg_corners.predict(X_imp)

    rows: list[dict] = []
    pois = bundle.poisson
    for i in range(len(X_imp)):
        r = raw_rows.iloc[i]
        home, away = r["homeTeam"], r["awayTeam"]
        gbm_p = aligned[i].astype(float)
        gbm_btts = float(p_btts_pos[i])

        # Poisson markets first (needed for optional blending).
        if pois is not None and home in pois.params and away in pois.params:
            lh, la = pois.lambdas(home, away)
            tg_poisson = lh + la
            ah = r["ah_line"] if "ah_line" in raw_rows.columns else np.nan
            pois_markets = score_matrix_markets(pois.score_matrix(home, away), ah_line=ah)
        else:
            tg_poisson = bundle.train_mean_tg
            lam = bundle.train_mean_tg / 2.0
            from .poisson import score_matrix

            pois_markets = score_matrix_markets(score_matrix(lam, lam), ah_line=np.nan)

        # Phase 5 Exp 2: blend GBM with Poisson using inner-validation weights.
        p_vec = gbm_p.copy()
        p_btts_final = gbm_btts
        if bundle.config.blend == "inner" and pois is not None and home in pois.params and away in pois.params:
            pois_p = np.array([pois_markets["pH_pois"], pois_markets["pD_pois"], pois_markets["pA_pois"]])
            p_vec = bundle.blend_w_1x2 * gbm_p + (1.0 - bundle.blend_w_1x2) * pois_p
            p_vec = p_vec / p_vec.sum() if p_vec.sum() > 0 else gbm_p
            p_btts_final = bundle.blend_w_btts * gbm_btts + (1.0 - bundle.blend_w_btts) * float(pois_markets["p_btts_pois"])

        p_h, p_d, p_a = (float(p_vec[0]), float(p_vec[1]), float(p_vec[2]))
        row: dict = {
            "pH": p_h, "pD": p_d, "pA": p_a,
            "pred_1x2": LABELS_1X2[int(np.argmax(p_vec))],
            "conf_1x2": float(p_vec.max()),
            "p_btts": float(p_btts_final),
            "pred_btts": "BTTS" if p_btts_final > 0.5 else "No BTTS",
            "tg_reg": float(tg_reg[i]),
            "tg_poisson": float(tg_poisson),
        }
        row.update(double_chance(p_h, p_d, p_a))
        row.update(pois_markets)
        for line in (1.5, 2.5, 3.5):
            row[f"p_over{line}_reg"] = poisson_over_prob(row["tg_reg"], line)
        if corners_reg is not None:
            from scipy.stats import poisson as _pois

            lam = float(max(corners_reg[i], 0.1))
            row["corners_reg"] = lam
            row["exp_corners_total"] = lam
            mode_c = int(np.floor(lam))
            row["most_likely_corners"] = mode_c
            row["p_most_likely_corners"] = float(_pois.pmf(mode_c, lam))
            for line in CORNERS_LINES:
                row[f"p_over{line}_corners"] = poisson_over_prob(lam, line)
        rows.append(row)
    return rows


def predict_dataframe(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    """Predictions Dict rows aligned to df rows (df carries homeTeam/awayTeam/FEATURES)."""
    return pd.DataFrame(_predict_rows(bundle, df, df), index=df.index)


def walk_forward(features: pd.DataFrame, cfg: ModelConfig = ModelConfig(),
                 start_frac: float = 0.5, step: int = 500) -> pd.DataFrame:
    """Expanding-window backtest. Returns one prediction row per tested match."""
    n = len(features)
    start = int(n * start_frac)
    out_frames: list[pd.DataFrame] = []
    pois = None
    i = start
    while i < n:
        j = min(i + step, n)
        train = features.iloc[:i]
        test = features.iloc[i:j]
        bundle = fit_models(train, cfg, poisson_model=None)
        if bundle.poisson is not None:
            pois = bundle.poisson
        elif pois is not None:
            bundle.poisson = pois  # guarded: fall back to previous fold's Poisson params
        preds = predict_dataframe(bundle, test)
        frame = test.reset_index(drop=True).copy()
        for c in preds.columns:
            frame[c] = preds[c].to_numpy()
        out_frames.append(frame)
        i = j
    if not out_frames:
        return pd.DataFrame(columns=features.columns)
    return pd.concat(out_frames, ignore_index=True)
