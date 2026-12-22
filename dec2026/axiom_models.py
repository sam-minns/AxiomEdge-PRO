#!/usr/bin/env python3
"""axiom_models.py - V210 Updated GeneticProgrammer, Purged CV, PSI & ModelTrainer."""

import random
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight

from axiom_config import ConfigModel, GeminiAnalyzer, TREX_AVAILABLE, logger, trex
from axiom_features import _triple_barrier_numba


def check_label_quality(df_train_labeled: pd.DataFrame, min_label_pct: float = 0.02) -> bool:
    if "target" not in df_train_labeled.columns or df_train_labeled["target"].abs().sum() == 0:
        logger.warning("  - LABEL SANITY CHECK FAILED: No non-zero labels generated.")
        return False
    counts = df_train_labeled["target"].value_counts(normalize=True)
    long_pct, short_pct = counts.get(1.0, counts.get(1, 0.0)), counts.get(-1.0, counts.get(-1, 0.0))
    if (long_pct + short_pct) < min_label_pct:
        logger.warning(f"  - LABEL SANITY CHECK FAILED: Trade labels ({long_pct + short_pct:.2%}) < {min_label_pct:.2%}.")
        return False
    logger.info(f"  - Label Sanity Check Passed. Longs={long_pct:.2%}, Shorts={short_pct:.2%}")
    return True


def _run_feature_learnability_test(df_train_labeled: pd.DataFrame, feature_list: List[str], target_col: str = "target") -> str:
    valid = [f for f in feature_list if f in df_train_labeled.columns]
    if not valid:
        return "Feature Learnability: No valid features found."
    X = df_train_labeled[valid].copy().fillna(df_train_labeled[valid].median())
    y = df_train_labeled[target_col]
    try:
        sample = min(len(X), 15000)
        scores = mutual_info_classif(X.iloc[-sample:], y.iloc[-sample:], random_state=42)
        top5 = pd.Series(scores, index=valid).sort_values(ascending=False).head(5)
        return "Feature Learnability (Top 5 MI): " + ", ".join(f"{k}: {v:.4f}" for k, v in top5.items())
    except Exception as e:
        return f"Feature Learnability Error: {e}"


def _label_distribution_report(df: pd.DataFrame, label_col: str = "target") -> str:
    if label_col not in df.columns:
        return "Label Distribution: Target missing."
    counts = df[label_col].value_counts(normalize=True)
    mapping = {-1.0: "Short", 0.0: "Hold", 1.0: "Long", -1: "Short", 0: "Hold", 1: "Long"}
    return f"Label Distribution: { {mapping.get(k, str(k)): f'{v:.2%}' for k, v in counts.items()} }"


# =============================================================================
# VECTORIZED & SAFE GENETIC PROGRAMMER
# =============================================================================
class GeneticProgrammer:
    def __init__(self, gene_pool: Dict, config: ConfigModel, population_size: int = 40,
                 generations: int = 15, mutation_rate: float = 0.15, crossover_rate: float = 0.7):
        self.config = config
        self.indicators = gene_pool.get("indicators", [])
        self.operators = [op for op in gene_pool.get("operators", [">", "<"]) if op in (">", "<", ">=", "<=")] or [">", "<"]
        self.constants = gene_pool.get("constants", [0, 25, 50, 75, 100])
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.population: List[Tuple[str, str]] = []

    def _create_individual_rule(self) -> str:
        ind1 = random.choice(self.indicators)
        op = random.choice(self.operators)
        val = random.choice(self.constants) if (random.random() < 0.55 or len(self.indicators) < 2) else random.choice([i for i in self.indicators if i != ind1])
        return f"({ind1} {op} {val})"

    def _create_individual_chromosome(self, depth: int = 2) -> str:
        rule = self._create_individual_rule()
        for _ in range(depth - 1):
            rule = f"({rule} {random.choice(['AND', 'OR'])} {self._create_individual_rule()})"
        return rule

    @staticmethod
    def _parse_and_eval_rule(rule_str: str, df: pd.DataFrame) -> pd.Series:
        clean = rule_str.replace(" AND ", " & ").replace(" OR ", " | ")
        if not re.match(r"^[A-Za-z0-9_\s\.\+\-\*/&\|<>=\(\)!]+$", clean) or "__" in clean:
            return pd.Series(False, index=df.index)
        try:
            res = df.eval(clean, engine="python")
            return res.fillna(False).astype(bool) if isinstance(res, pd.Series) else pd.Series(False, index=df.index)
        except Exception:
            return pd.Series(False, index=df.index)

    def evaluate_fitness(self, chromosome: Tuple[str, str], df_eval: pd.DataFrame) -> float:
        long_sig = self._parse_and_eval_rule(chromosome[0], df_eval)
        short_sig = self._parse_and_eval_rule(chromosome[1], df_eval)
        sig = np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0))
        if int(np.sum(sig != 0)) < 10:
            return -10.0

        outcomes = _triple_barrier_numba(
            df_eval["Close"].to_numpy(np.float64), df_eval["High"].to_numpy(np.float64),
            df_eval["Low"].to_numpy(np.float64), df_eval["ATR"].to_numpy(np.float64),
            self.config.TP_ATR_MULTIPLIER, self.config.SL_ATR_MULTIPLIER, self.config.LOOKAHEAD_CANDLES,
        )
        rr = self.config.TP_ATR_MULTIPLIER / self.config.SL_ATR_MULTIPLIER
        pnl = np.where(sig == outcomes, rr, np.where(sig != 0, -1.0, 0.0)) - np.where(sig != 0, 0.05, 0.0)
        trade_pnl = pnl[sig != 0]
        eq = np.cumsum(trade_pnl)
        peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
        max_dd = float(np.max(peak - eq)) if len(eq) else 1.0
        return (float(eq[-1]) / max(max_dd, 1.0)) - (len(chromosome[0]) + len(chromosome[1])) / 1000.0

    def run_evolution(self, df_eval: pd.DataFrame) -> Tuple[Tuple[str, str], float]:
        if not self.indicators:
            return ("(RSI < 35)", "(RSI > 65)"), -10.0
        self.population = [(self._create_individual_chromosome(random.randint(1, 3)),
                            self._create_individual_chromosome(random.randint(1, 3))) for _ in range(self.population_size)]
        best_chromo, best_fit = self.population[0], -np.inf
        for gen in range(self.generations):
            scores = [self.evaluate_fitness(c, df_eval) for c in self.population]
            top_idx = int(np.argmax(scores))
            if scores[top_idx] > best_fit:
                best_fit, best_chromo = scores[top_idx], self.population[top_idx]
            logger.info(f"  - GP Gen {gen + 1}/{self.generations} | Gen Best: {scores[top_idx]:.3f} | Overall: {best_fit:.3f}")
            next_pop = [self.population[top_idx]]
            while len(next_pop) < self.population_size:
                p1 = self.population[max(random.sample(range(len(self.population)), min(5, len(self.population))), key=lambda i: scores[i])]
                p2 = self.population[max(random.sample(range(len(self.population)), min(5, len(self.population))), key=lambda i: scores[i])]
                child = (p1[0], p2[1]) if random.random() < self.crossover_rate else p1
                if random.random() < self.mutation_rate:
                    child = (self._create_individual_chromosome(2), child[1]) if random.random() < 0.5 else (child[0], self._create_individual_chromosome(2))
                next_pop.append(child)
            self.population = next_pop
        return best_chromo, best_fit


def apply_genetic_rules_to_df(full_df: pd.DataFrame, rules: Tuple[str, str]) -> pd.DataFrame:
    df_out = full_df.copy()
    long_sig = GeneticProgrammer._parse_and_eval_rule(rules[0], df_out)
    short_sig = GeneticProgrammer._parse_and_eval_rule(rules[1], df_out)
    df_out["primary_model_signal"] = np.where(long_sig & ~short_sig, 1, np.where(short_sig & ~long_sig, -1, 0)).astype(np.int8)
    return df_out


# =============================================================================
# PURGED TIME-SERIES CV, PSI, & TRAINED BUNDLE
# =============================================================================
class PurgedTimeSeriesSplit:
    def __init__(self, n_splits: int = 3, purge_gap: int = 64, embargo_pct: float = 0.01):
        self.n_splits = n_splits
        self.purge_gap = purge_gap
        self.embargo_pct = embargo_pct

    def split(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        n = len(X)
        fold_size = n // (self.n_splits + 1)
        eff_purge = min(self.purge_gap, max(1, fold_size // 3))
        embargo = max(1, int(n * self.embargo_pct))
        for k in range(1, self.n_splits + 1):
            train_end = fold_size * k - eff_purge
            val_start = fold_size * k + embargo
            val_end = min(n, fold_size * (k + 1))
            if train_end > 40 and val_end - val_start > 20:
                yield np.arange(0, train_end), np.arange(val_start, val_end)


def calculate_psi(expected_edges: np.ndarray, actual: np.ndarray) -> float:
    clean = actual[~np.isnan(actual)]
    if len(clean) < 20 or len(expected_edges) < 3:
        return 0.0
    counts, _ = np.histogram(clean, bins=expected_edges)
    act_pct = np.clip(counts / max(1, len(clean)), 1e-4, 1.0)
    exp_pct = np.full(len(act_pct), 1.0 / len(act_pct))
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


@dataclass
class TrainedBundle:
    version: str
    trained_at_utc: str
    strategy_name: str
    pipelines: Dict[str, Any]
    feature_list: List[str]
    tf_roles: Dict[str, Optional[str]]
    sl_atr: float
    tp_atr: float
    lookahead_candles: int
    min_ev_atr: float
    threshold: float
    is_meta_model: bool
    psi_baseline: Dict[str, np.ndarray]
    shap_summary: Optional[pd.DataFrame]
    macro_tickers: Dict[str, str]
    anomaly_detector: Optional[Any] = None
    anomaly_features: Optional[List[str]] = None
    gp_rules: Optional[Tuple[str, str]] = None


# =============================================================================
# MODEL TRAINER (LEAKAGE-FREE, PURGED CV, CALIBRATED, NOISE-PRUNED)
# =============================================================================
class ModelTrainer:
    ANOMALY_FEATURES = [
        "ATR", "NATR", "bollinger_bandwidth", "RSI", "RealVolume", "candle_body_size_vs_atr",
        "pct_change", "MACD_hist_atr", "wick_to_body_ratio", "RSI_zscore", "volume_ma_ratio", "volatility_hawkes",
    ]

    def __init__(self, config: ConfigModel, gemini_analyzer: GeminiAnalyzer):
        self.config = config
        self.gemini_analyzer = gemini_analyzer
        self.shap_summary: Optional[pd.DataFrame] = None
        self.best_threshold: float = 0.55
        self.classification_report_str: str = "Classification report not generated."
        self.class_weights: Dict[int, float] = {}

    def _remove_redundant_features(self, df: pd.DataFrame, threshold: float = 0.94) -> List[str]:
        valid = [c for c in df.columns if df[c].std() > 1e-7]
        if len(valid) < 2:
            return valid
        corr = df[valid].corr(method="spearman").abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop = {col for col in upper.columns if any(upper[col] > threshold)}
        return [c for c in valid if c not in drop]

    def _select_features_with_trex(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        if not TREX_AVAILABLE:
            return self._select_elite_features(X, y, list(X.columns))
        X_clean = X.fillna(X.median())
        y_bin = y.apply(lambda v: 0 if v == 1 else 1) if y.nunique() > 2 else y.astype(int)
        if X_clean.shape[1] < 2:
            return list(X_clean.columns)
        try:
            sample = min(len(X_clean), 15000)
            res = trex(X=X_clean.iloc[-sample:].to_numpy(), y=y_bin.iloc[-sample:].to_numpy(), tFDR=0.2, verbose=False)
            idx = res.get("selected_var", [])
            sel = X_clean.columns[idx].tolist() if len(idx) > 0 else []
            if len(sel) >= 4:
                return sel
        except Exception as e:
            logger.warning(f"TRexSelector fallback to Mutual Info ({e})")
        return self._select_elite_features(X, y, list(X.columns))

    def _select_elite_features(self, X: pd.DataFrame, y: pd.Series, all_features: List[str], top_n: int = 50, final_n: int = 25, corr_threshold: float = 0.75) -> List[str]:
        valid = [f for f in all_features if f in X.columns and X[f].var() > 1e-6]
        if not valid:
            return all_features[:min(8, len(all_features))]
        X_cand = X[valid].fillna(X[valid].median())
        sample = min(len(X_cand), 20000)
        mi = mutual_info_classif(X_cand.iloc[-sample:], y.iloc[-sample:], random_state=42)
        mi_ser = pd.Series(mi, index=valid).sort_values(ascending=False)
        top = mi_ser.head(top_n).index.tolist()
        corr = X_cand[top].corr(method="spearman").abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop = set()
        for col in upper.columns:
            if len(top) - len(drop) <= final_n:
                break
            if any(upper[col] > corr_threshold):
                drop.add(col)
        elite = [f for f in top if f not in drop][:final_n]
        return elite if len(elite) >= 5 else mi_ser.head(min(12, len(mi_ser))).index.tolist()

    def _prune_below_noise(self, model: Pipeline, X_val: pd.DataFrame, y_val: pd.Series, features: List[str]) -> List[str]:
        probes = [n for n in ("noise_1", "noise_2") if n in features]
        clean = [f for f in features if f not in ("noise_1", "noise_2")]
        if not probes or len(X_val) < 100:
            return clean
        try:
            perm = permutation_importance(model, X_val, y_val, n_repeats=3, random_state=42, n_jobs=1)
            imp = pd.Series(perm.importances_mean, index=features)
            floor = max(0.0, float(imp[probes].max()))
            kept = [f for f in clean if imp[f] > floor]
            logger.info(f"  - Noise-probe pruning: floor={floor:.5f}, kept {len(kept)}/{len(clean)} features.")
            return kept if len(kept) >= 4 else clean[:8]
        except Exception:
            return clean

    def train(self, df_train: pd.DataFrame, feature_list: List[str], strategy_details: Dict,
              strategic_directive: str, tf_roles: Dict[str, Optional[str]],
              macro_tickers: Dict[str, str], gp_rules: Optional[Tuple[str, str]] = None) -> Optional[Tuple[TrainedBundle, float, float]]:
        is_meta = bool(strategy_details.get("requires_meta_labeling", False))
        feats = [f for f in feature_list if f in df_train.columns]
        for probe in ("noise_1", "noise_2"):
            if probe in df_train.columns and probe not in feats:
                feats.append(probe)

        if not feats or "target" not in df_train.columns:
            return None

        X_init = df_train[feats].copy().fillna(0.0)
        if is_meta:
            y_all = df_train["target"].astype(int)
            num_classes = 2
        else:
            y_all = df_train["target"].map({-1: 0, 0: 1, 1: 2}).fillna(1).astype(int)
            num_classes = 3

        if y_all.nunique() < num_classes or len(X_init) < 250:
            return None

        pruned = self._remove_redundant_features(X_init, threshold=0.95)
        X_pruned = X_init[pruned]
        if self.config.FEATURE_SELECTION_METHOD == "trex":
            elite = self._select_features_with_trex(X_pruned, y_all)
        else:
            elite = self._select_elite_features(X_pruned, y_all, pruned)

        for probe in ("noise_1", "noise_2"):
            if probe in X_init.columns and probe not in elite:
                elite.append(probe)

        X_elite = X_init[elite].copy()
        self.class_weights = dict(zip(np.unique(y_all), compute_class_weight("balanced", classes=np.unique(y_all), y=y_all)))

        # State-aware Purged Optuna Optimization
        state_rules = self.config.STATE_BASED_CONFIG[self.config.operating_state]
        obj_names = state_rules.get("optimization_objective", ["maximize_f1", "maximize_log_trades"])
        cv = PurgedTimeSeriesSplit(n_splits=3, purge_gap=self.config.LOOKAHEAD_CANDLES)
        rr = self.config.TP_ATR_MULTIPLIER / self.config.SL_ATR_MULTIPLIER

        def custom_objective(trial: optuna.Trial) -> Tuple[float, float]:
            params = {
                "objective": "multi:softprob" if num_classes > 2 else "binary:logistic",
                "eval_metric": "mlogloss" if num_classes > 2 else "logloss",
                "tree_method": "hist",
                "n_jobs": -1,
                "random_state": 42,
                "n_estimators": trial.suggest_int("n_estimators", 80, 500, step=40),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.18, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "gamma": trial.suggest_float("gamma", 0.0, 4.0),
            }
            if num_classes > 2:
                params["num_class"] = num_classes

            f1s, acts, sortinos, pnls = [], [], [], []
            for tr_idx, va_idx in cv.split(X_elite, y_all):
                y_tr, y_va = y_all.iloc[tr_idx], y_all.iloc[va_idx]
                if y_tr.nunique() < num_classes or y_va.nunique() < 2:
                    continue
                sc = RobustScaler()
                X_tr = sc.fit_transform(X_elite.iloc[tr_idx])
                X_va = sc.transform(X_elite.iloc[va_idx])
                clf = xgb.XGBClassifier(**params, early_stopping_rounds=35)
                clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                preds = clf.predict(X_va)

                y_va_arr = y_va.to_numpy()
                if num_classes > 2:
                    f1 = f1_score(y_va_arr, preds, average="weighted", labels=[0, 2], zero_division=0)
                    nt = int(np.sum(preds != 1))
                    pnl = np.where(preds == 2, np.where(y_va_arr == 2, rr, -1.0), np.where(preds == 0, np.where(y_va_arr == 0, rr, -1.0), 0.0))
                else:
                    f1 = f1_score(y_va_arr, preds, zero_division=0)
                    nt = int(np.sum(preds == 1))
                    pnl = np.where(preds == 1, np.where(y_va_arr == 1, rr, -1.0), 0.0)

                f1s.append(f1)
                acts.append(np.log1p(nt) / np.log1p(len(y_va_arr)))
                pnls.append(float(np.sum(pnl)))
                neg = pnl[pnl < 0]
                ds = float(np.std(neg)) if len(neg) > 1 else 1.0
                sortinos.append(float(np.mean(pnl)) / max(ds, 1e-6))

            if not f1s:
                return 0.0, -10.0
            primary = float(np.mean(pnls)) if obj_names[0] == "maximize_pnl" else (float(np.mean(sortinos)) if obj_names[0] == "maximize_sortino" else float(np.mean(f1s)))
            secondary = -float(np.mean(acts)) if obj_names[1] == "minimize_trades" else float(np.mean(acts))
            return primary, secondary

        study = optuna.create_study(directions=["maximize", "maximize"], pruner=optuna.pruners.MedianPruner())
        study.optimize(custom_objective, n_trials=self.config.OPTUNA_TRIALS, n_jobs=1, timeout=1800)
        sys.stdout.write("\n")
        if not study.best_trials:
            return None

        best_trial = study.best_trials[0] if len(study.best_trials) == 1 else next(
            (t for t in study.best_trials if t.number == self.gemini_analyzer.select_best_tradeoff(study.best_trials, self.config.RISK_PROFILE, strategic_directive)),
            study.best_trials[0],
        )

        # Chronological holdout split with purge gap for noise pruning & threshold calibration
        split_idx = int(len(X_elite) * 0.8)
        purge = min(self.config.LOOKAHEAD_CANDLES, split_idx // 4)
        X_tr_raw, y_tr = X_elite.iloc[: split_idx - purge], y_all.iloc[: split_idx - purge]
        X_va_raw, y_va = X_elite.iloc[split_idx:], y_all.iloc[split_idx:]
        if y_tr.nunique() < num_classes:
            return None

        xgb_params = {
            "objective": "multi:softprob" if num_classes > 2 else "binary:logistic",
            "eval_metric": "mlogloss" if num_classes > 2 else "logloss",
            "tree_method": "hist",
            "n_jobs": -1,
            "random_state": 42,
            **best_trial.params,
        }
        if num_classes > 2:
            xgb_params["num_class"] = num_classes

        probe_pipe = Pipeline([("scaler", RobustScaler()), ("model", xgb.XGBClassifier(**xgb_params))])
        probe_pipe.fit(X_tr_raw, y_tr)
        final_features = self._prune_below_noise(probe_pipe, X_va_raw, y_va, elite)

        # Holdout classification report & best threshold
        val_pipe = Pipeline([("scaler", RobustScaler()), ("model", xgb.XGBClassifier(**xgb_params))])
        val_pipe.fit(X_tr_raw[final_features], y_tr)
        probs = val_pipe.predict_proba(X_va_raw[final_features])

        best_f1, best_th, best_preds = -1.0, 0.50, None
        for th in np.arange(0.38, 0.86, 0.05):
            if num_classes > 2:
                preds = np.where(np.max(probs, axis=1) >= th, np.argmax(probs, axis=1), 1)
                score = f1_score(y_va, preds, average="weighted", labels=[0, 2], zero_division=0)
            else:
                preds = (probs[:, 1] >= th).astype(int)
                score = f1_score(y_va, preds, zero_division=0)
            if score > best_f1:
                best_f1, best_th, best_preds = score, float(th), preds
        self.best_threshold = best_th

        if best_preds is not None:
            names = ["Sell", "Hold", "Buy"] if num_classes == 3 else ["Hold", "Trade"]
            self.classification_report_str = classification_report(y_va, best_preds, target_names=names, zero_division=0)

        # Fit calibrated final pipeline on full training slice (contiguous KFold)
        X_final = X_init[final_features]
        cal_pipe = CalibratedClassifierCV(
            Pipeline([("scaler", RobustScaler()), ("model", xgb.XGBClassifier(**xgb_params))]),
            method="sigmoid",
            cv=KFold(n_splits=3, shuffle=False),
        )
        cal_pipe.fit(X_final, y_all)

        # Fit IsolationForest strictly inside training window (no test leakage)
        anom_feats = [f for f in self.ANOMALY_FEATURES if f in df_train.columns]
        anom_model = None
        if anom_feats:
            df_anom = df_train[anom_feats].dropna()
            if len(df_anom) >= 50:
                anom_model = IsolationForest(contamination=self.config.anomaly_contamination_factor, random_state=42).fit(df_anom)

        # Subsampled SHAP (<= 2000 rows)
        if self.config.CALCULATE_SHAP_VALUES:
            raw_xgb = val_pipe.named_steps["model"]
            X_sc = val_pipe.named_steps["scaler"].transform(X_final.iloc[-min(len(X_final), 2000):])
            vals = shap.TreeExplainer(raw_xgb)(X_sc).values
            imp = np.abs(vals).mean(axis=0).mean(axis=-1) if vals.ndim == 3 else np.abs(vals).mean(axis=0)
            self.shap_summary = pd.DataFrame({"SHAP_Importance": imp.flatten()}, index=final_features).sort_values("SHAP_Importance", ascending=False)

        # PSI decile bin edges
        psi_base = {}
        for col in final_features:
            arr = X_final[col].dropna().to_numpy()
            if len(arr) >= 50:
                edges = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, 11)))
                if len(edges) >= 3:
                    psi_base[col] = edges

        bundle = TrainedBundle(
            version=self.config.REPORT_LABEL,
            trained_at_utc=datetime.now(timezone.utc).isoformat(),
            strategy_name=self.config.strategy_name,
            pipelines={"primary": cal_pipe},
            feature_list=final_features,
            tf_roles=tf_roles,
            sl_atr=self.config.SL_ATR_MULTIPLIER,
            tp_atr=self.config.TP_ATR_MULTIPLIER,
            lookahead_candles=self.config.LOOKAHEAD_CANDLES,
            min_ev_atr=self.config.MIN_EV_ATR_GATE,
            threshold=best_th,
            is_meta_model=is_meta,
            psi_baseline=psi_base,
            shap_summary=self.shap_summary,
            macro_tickers=macro_tickers,
            anomaly_detector=anom_model,
            anomaly_features=anom_feats,
            gp_rules=gp_rules,
        )
        return bundle, best_th, max(best_f1, 0.0)
