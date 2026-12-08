"""Step 2 – model development: algorithm comparison, final tuning and refit, operating threshold.

Model-training part of the analysis script used for the paper (PSG_Code_vif.py), without figures, SHAP, decision
curves, DeLong tests, error/subgroup analyses and table formatting. The model factories, imbalance handling, Optuna
search spaces, repeated nested cross-validation and final tuning below are copied unchanged from that script.

Design
  * all model and threshold selection uses the development TRAINING set only
  * 11 algorithms compared by repeated nested CV (5 outer folds x 3 repeats; 3 inner folds; 60 Optuna TPE trials per
    inner optimization; imbalance handling – none / class weights / random oversampling / SMOTE – tuned jointly)
  * the algorithm with the highest OOF AUROC is retuned (5-fold CV, 60 trials) and refit on the whole training set
  * thresholds are derived from the training-set OOF predictions of that algorithm; the operating threshold reported
    in the paper is the one giving a sensitivity of 0.80
  * hold-out and external cohorts are only scored with the fixed model and threshold

Usage (after preprocess.py)
  python train.py --work work --out results                 # full analysis (several hours, mostly tree ensembles)
  python train.py --work work --out results --algorithms ShrinkageLDA   # selected algorithm only
Outputs (in --out): algorithm_comparison.csv, outer_folds.csv, oof_<algorithm>.csv, thresholds.csv, performance.csv,
                    final_model.joblib, final_model_params.json, metadata.json, optuna/ (trial logs)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.base import BaseEstimator
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ------------------------------------------------------------ settings (as in the paper)
RANDOM_STATE = 42
OUTER_FOLDS = 5
OUTER_REPEATS = 3
INNER_FOLDS = 3
FINAL_TUNING_FOLDS = 5
N_OPTUNA_TRIALS = 60
N_BOOTSTRAP = 2000
SENSITIVITY_TARGETS = [0.80, 0.85, 0.90]
OPERATING_THRESHOLD = "Sensitivity_0.80"
USE_XGBOOST = True
USE_LIGHTGBM = True
USE_CATBOOST = True
MODEL_N_JOBS = 1
OPTUNA_SHOW_PROGRESS = False
LABEL_COL = "DEP label"
CSV_DIR = Path("results") / "optuna"  # set in main()

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ------------------------------------------------------------ metrics and thresholds
def bootstrap_auc_ci(y_true, y_prob, n_bootstrap: int = N_BOOTSTRAP, seed: int = RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    aucs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_true), len(y_true))
        if np.unique(y_true[idx]).size < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    return tuple(np.percentile(aucs, [2.5, 97.5])) if aucs else (np.nan, np.nan)


def threshold_for_target_sensitivity(y_true, y_prob, target_sensitivity: float) -> float:
    """Highest-specificity threshold among those reaching at least the target sensitivity."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    eligible = np.where(tpr >= target_sensitivity)[0]
    if len(eligible) == 0:
        return 0.0
    return float(thresholds[eligible[np.argmax(1.0 - fpr[eligible])]])


def youden_threshold(y_true, y_prob) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return float(thresholds[np.argmax(tpr - fpr)])


def evaluate(y_true, y_prob, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    lo, hi = bootstrap_auc_ci(y_true, y_prob)
    div = lambda a, b: float(a / b) if b else np.nan
    return {"N": int(len(y_true)), "Cases": int(np.sum(y_true)), "Prevalence": float(np.mean(y_true)),
            "AUROC": float(roc_auc_score(y_true, y_prob)), "AUROC_CI_low": float(lo), "AUROC_CI_high": float(hi),
            "AUPRC": float(average_precision_score(y_true, y_prob)), "Brier": float(brier_score_loss(y_true, y_prob)),
            "Threshold": float(threshold), "Sensitivity": div(tp, tp + fn), "Specificity": div(tn, tn + fp),
            "PPV": div(tp, tp + fp), "NPV": div(tn, tn + fn), "TP": int(tp), "FP": int(fp), "FN": int(fn),
            "TN": int(tn)}


# ============================================================
# 5. OPTUNA MODEL FACTORIES AND IMBALANCE STRATEGIES
# ============================================================

@dataclass
class ModelSpec:
    supports_class_weight: bool = True


def build_model_specs() -> Dict[str, ModelSpec]:
    specs = {
        "LogisticRegression": ModelSpec(True),
        "ElasticNetLogistic": ModelSpec(True),
        "QuadraticLogistic": ModelSpec(True),
        "ShrinkageLDA": ModelSpec(False),
        "RBF_SVM": ModelSpec(True),
        "RandomForest": ModelSpec(True),
        "ExtraTrees": ModelSpec(True),
        "HistGradientBoosting": ModelSpec(False),
    }
    if USE_XGBOOST:
        try:
            import xgboost  # noqa: F401
            specs["XGBoost"] = ModelSpec(True)
        except ImportError:
            print("WARNING: xgboost unavailable; skipped.")
    if USE_LIGHTGBM:
        try:
            import lightgbm  # noqa: F401
            specs["LightGBM"] = ModelSpec(True)
        except ImportError:
            print("WARNING: lightgbm unavailable; skipped.")
    if USE_CATBOOST:
        try:
            import catboost  # noqa: F401
            specs["CatBoost"] = ModelSpec(True)
        except ImportError:
            print("WARNING: catboost unavailable; skipped.")
    return specs


def suggest_imbalance_method(trial: optuna.Trial, supports_class_weight: bool) -> str:
    methods = ["none", "random_over", "smote"]
    if supports_class_weight:
        methods.insert(1, "class_weight")
    return trial.suggest_categorical("imbalance_method", methods)


def build_sampler(trial: optuna.Trial, method: str):
    if method == "random_over":
        ratio = trial.suggest_float("sampling_strategy", 0.20, 1.00, step=0.10)
        return RandomOverSampler(sampling_strategy=ratio, random_state=RANDOM_STATE)
    if method == "smote":
        ratio = trial.suggest_float("sampling_strategy", 0.20, 1.00, step=0.10)
        k = trial.suggest_int("smote_k_neighbors", 3, 7)
        return SMOTE(
            sampling_strategy=ratio,
            k_neighbors=k,
            random_state=RANDOM_STATE,
        )
    return "passthrough"


def build_trial_pipeline(
    trial: optuna.Trial,
    model_name: str,
    supports_class_weight: bool,
    y_reference: np.ndarray,
) -> Pipeline:
    method = suggest_imbalance_method(trial, supports_class_weight)
    class_weight = "balanced" if method == "class_weight" else None
    sampler = build_sampler(trial, method)
    scaler: Any = StandardScaler()
    poly: Any = "passthrough"

    if model_name == "LogisticRegression":
        estimator = LogisticRegression(
            C=trial.suggest_float("C", 1e-4, 1e3, log=True),
            penalty=trial.suggest_categorical("penalty", ["l1", "l2"]),
            solver="saga", max_iter=20000, class_weight=class_weight,
            random_state=RANDOM_STATE,
        )
    elif model_name == "ElasticNetLogistic":
        estimator = LogisticRegression(
            C=trial.suggest_float("C", 1e-4, 1e3, log=True),
            l1_ratio=trial.suggest_float("l1_ratio", 0.0, 1.0),
            penalty="elasticnet", solver="saga", max_iter=25000,
            class_weight=class_weight, random_state=RANDOM_STATE,
        )
    elif model_name == "QuadraticLogistic":
        poly = PolynomialFeatures(
            degree=2, include_bias=False,
            interaction_only=trial.suggest_categorical("interaction_only", [True, False]),
        )
        estimator = LogisticRegression(
            C=trial.suggest_float("C", 1e-5, 10.0, log=True),
            l1_ratio=trial.suggest_float("l1_ratio", 0.2, 1.0),
            penalty="elasticnet", solver="saga", max_iter=30000,
            class_weight=class_weight, random_state=RANDOM_STATE,
        )
    elif model_name == "ShrinkageLDA":
        estimator = LinearDiscriminantAnalysis(
            solver="lsqr",
            shrinkage=trial.suggest_categorical(
                "shrinkage", ["auto", 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9]
            ),
        )
    elif model_name == "RBF_SVM":
        estimator = SVC(
            kernel="rbf", probability=True,
            C=trial.suggest_float("C", 1e-3, 1e3, log=True),
            gamma=trial.suggest_float("gamma", 1e-5, 1.0, log=True),
            class_weight=class_weight, random_state=RANDOM_STATE,
        )
    elif model_name in {"RandomForest", "ExtraTrees"}:
        scaler = "passthrough"
        cls = RandomForestClassifier if model_name == "RandomForest" else ExtraTreesClassifier
        estimator = cls(
            n_estimators=trial.suggest_int("n_estimators", 300, 1600, step=100),
            max_depth=trial.suggest_categorical("max_depth", [None, 2, 3, 4, 5, 7, 10]),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 30),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 15),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0]),
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            class_weight=class_weight,
            random_state=RANDOM_STATE, n_jobs=MODEL_N_JOBS,
        )
    elif model_name == "HistGradientBoosting":
        scaler = "passthrough"
        estimator = HistGradientBoostingClassifier(
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            max_iter=trial.suggest_int("max_iter", 100, 800, step=50),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 3, 31),
            max_depth=trial.suggest_categorical("max_depth", [None, 2, 3, 4, 5]),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 50),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-4, 10.0, log=True),
            early_stopping=True, validation_fraction=0.15,
            random_state=RANDOM_STATE,
        )
    elif model_name == "XGBoost":
        from xgboost import XGBClassifier
        scaler = "passthrough"
        positives = max(int(np.sum(y_reference == 1)), 1)
        negatives = max(int(np.sum(y_reference == 0)), 1)
        spw = negatives / positives if method == "class_weight" else 1.0
        estimator = XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
            max_depth=trial.suggest_int("max_depth", 1, 5),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
            gamma=trial.suggest_float("gamma", 0.0, 2.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-5, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
            scale_pos_weight=spw, objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=RANDOM_STATE, n_jobs=MODEL_N_JOBS,
        )
    elif model_name == "LightGBM":
        from lightgbm import LGBMClassifier
        scaler = "passthrough"
        estimator = LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
            num_leaves=trial.suggest_int("num_leaves", 3, 31),
            max_depth=trial.suggest_categorical("max_depth", [-1, 2, 3, 4, 5, 7]),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 60),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-5, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-5, 20.0, log=True),
            class_weight=class_weight, objective="binary", verbosity=-1,
            random_state=RANDOM_STATE, n_jobs=MODEL_N_JOBS,
        )
    elif model_name == "CatBoost":
        from catboost import CatBoostClassifier
        scaler = "passthrough"
        estimator = CatBoostClassifier(
            iterations=trial.suggest_int("iterations", 200, 1200, step=100),
            depth=trial.suggest_int("depth", 2, 7),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            random_strength=trial.suggest_float("random_strength", 0.0, 5.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
            auto_class_weights="Balanced" if method == "class_weight" else None,
            loss_function="Logloss", eval_metric="AUC", verbose=False,
            allow_writing_files=False, random_seed=RANDOM_STATE, thread_count=MODEL_N_JOBS,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return Pipeline([
        ("poly", poly),
        ("scaler", scaler),
        ("sampler", sampler),
        ("model", estimator),
    ])


def optimize_model(
    X: pd.DataFrame,
    y: np.ndarray,
    model_name: str,
    spec: ModelSpec,
    cv: StratifiedKFold,
    seed: int,
) -> Tuple[Pipeline, Dict[str, Any], float, pd.DataFrame]:
    def objective(trial: optuna.Trial) -> float:
        fold_scores = []
        for fold_no, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
            pipeline = build_trial_pipeline(trial, model_name, spec.supports_class_weight, y[tr_idx])
            try:
                pipeline.fit(X.iloc[tr_idx], y[tr_idx])
                prob = pipeline.predict_proba(X.iloc[va_idx])[:, 1]
                score = roc_auc_score(y[va_idx], prob)
            except Exception as exc:
                trial.set_user_attr("failure", str(exc))
                return 0.5
            fold_scores.append(score)
            trial.report(float(np.mean(fold_scores)), step=fold_no)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=seed, multivariate=True),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=1),
    )
    study.optimize(
        objective,
        n_trials=N_OPTUNA_TRIALS,
        show_progress_bar=OPTUNA_SHOW_PROGRESS,
        gc_after_trial=True,
    )
    best_trial = study.best_trial
    final_pipeline = build_trial_pipeline(
        best_trial, model_name, spec.supports_class_weight, y
    )
    final_pipeline.fit(X, y)
    trials_df = study.trials_dataframe()
    return final_pipeline, best_trial.params, float(best_trial.value), trials_df


# ============================================================
# 6. REPEATED NESTED CROSS-VALIDATION WITH OPTUNA
# ============================================================

def nested_cv_oof_predictions(
    X: pd.DataFrame,
    y: np.ndarray,
    spec: ModelSpec,
    model_name: str,
    feature_set_name: str,
) -> Tuple[np.ndarray, pd.DataFrame]:
    outer_cv = RepeatedStratifiedKFold(
        n_splits=OUTER_FOLDS, n_repeats=OUTER_REPEATS,
        random_state=RANDOM_STATE,
    )
    oof_sum = np.zeros(len(y), dtype=float)
    oof_count = np.zeros(len(y), dtype=int)
    fold_rows = []
    total_folds = OUTER_FOLDS * OUTER_REPEATS

    for split_number, (train_idx, valid_idx) in enumerate(outer_cv.split(X, y), start=1):
        repeat = (split_number - 1) // OUTER_FOLDS + 1
        fold = (split_number - 1) % OUTER_FOLDS + 1
        inner_cv = StratifiedKFold(
            n_splits=INNER_FOLDS, shuffle=True,
            random_state=RANDOM_STATE + split_number,
        )
        fitted, params, inner_auc, trials = optimize_model(
            X.iloc[train_idx], y[train_idx], model_name, spec,
            inner_cv, RANDOM_STATE + split_number,
        )
        fold_prob = fitted.predict_proba(X.iloc[valid_idx])[:, 1]
        oof_sum[valid_idx] += fold_prob
        oof_count[valid_idx] += 1
        outer_auc = roc_auc_score(y[valid_idx], fold_prob)
        fold_rows.append({
            "Feature_set": feature_set_name,
            "Algorithm": model_name,
            "Repeat": repeat,
            "Outer_fold": fold,
            "Inner_best_AUROC": inner_auc,
            "Outer_AUROC": outer_auc,
            "Outer_AUPRC": average_precision_score(y[valid_idx], fold_prob),
            "Best_imbalance_method": params.get("imbalance_method", "none"),
            "Best_params": json.dumps(params, ensure_ascii=False, default=str),
        })
        trials.to_csv(
            CSV_DIR / f"OPTUNA_TRIALS_{model_name}_R{repeat}_F{fold}.csv",
            index=False, encoding="utf-8-sig",
        )
        print(
            f"[{feature_set_name} | {model_name}] split {split_number}/{total_folds} "
            f"(repeat {repeat}, fold {fold}): AUROC={outer_auc:.3f}, "
            f"imbalance={params.get('imbalance_method', 'none')}"
        )
    if np.any(oof_count != OUTER_REPEATS):
        raise RuntimeError("Repeated OOF prediction counts are inconsistent.")
    return oof_sum / oof_count, pd.DataFrame(fold_rows)


def fit_final_tuned_model(
    X: pd.DataFrame,
    y: np.ndarray,
    spec: ModelSpec,
    model_name: str,
) -> Tuple[BaseEstimator, Dict[str, Any], float]:
    cv = StratifiedKFold(
        n_splits=FINAL_TUNING_FOLDS, shuffle=True,
        random_state=RANDOM_STATE,
    )
    estimator, params, auc, trials = optimize_model(
        X, y, model_name, spec, cv, RANDOM_STATE + 10000
    )
    trials.to_csv(
        CSV_DIR / f"OPTUNA_FINAL_TUNING_{model_name}.csv",
        index=False, encoding="utf-8-sig",
    )
    return estimator, params, auc



# ------------------------------------------------------------ main
def main() -> None:
    global CSV_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work", help="folder written by preprocess.py")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--algorithms", nargs="*", default=None,
                    help="restrict the comparison to these algorithms (default: all 11)")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    CSV_DIR = out / "optuna"
    CSV_DIR.mkdir(parents=True, exist_ok=True)

    features = json.load(open(work / "selected_features.json", encoding="utf-8"))["selected_features"]
    dev = pd.read_csv(work / "development.csv")
    ext = pd.read_csv(work / "external.csv")
    train = dev[dev["set"] == "train"].sort_values("order").reset_index(drop=True)
    hold = dev[dev["set"] == "holdout"].sort_values("order").reset_index(drop=True)
    X_train, y_train = train[features], train[LABEL_COL].to_numpy(int)
    print(f"{len(features)} predictors; training {len(train)}, hold-out {len(hold)}, external {len(ext)}")

    # ---- Stage 1: algorithm comparison (repeated nested CV, training set only)
    specs = build_model_specs()
    if a.algorithms:
        specs = {k: v for k, v in specs.items() if k in a.algorithms}
        if not specs:
            raise ValueError(f"unknown algorithms {a.algorithms}")
    oof, folds, rows = {}, [], []
    for name, spec in specs.items():
        p, fold_table = nested_cv_oof_predictions(X_train, y_train, spec, name, "VIF10_17_predictors")
        oof[name] = p
        folds.append(fold_table)
        lo, hi = bootstrap_auc_ci(y_train, p)
        rows.append({"Algorithm": name, "AUROC": roc_auc_score(y_train, p), "AUROC_CI_low": lo, "AUROC_CI_high": hi,
                     "AUPRC": average_precision_score(y_train, p)})
        pd.DataFrame({"order": train["order"], "y": y_train, "oof_probability": p}).to_csv(
            out / f"oof_{name}.csv", index=False)
    comp = pd.DataFrame(rows).sort_values(["AUROC", "AUPRC"], ascending=False).reset_index(drop=True)
    comp.to_csv(out / "algorithm_comparison.csv", index=False)
    pd.concat(folds, ignore_index=True).to_csv(out / "outer_folds.csv", index=False)
    best = str(comp.iloc[0]["Algorithm"])
    print(comp.round(3).to_string(index=False))
    print("selected algorithm:", best)

    # ---- Stage 2: final tuning and refit on the whole training set
    model, params, tune_auc = fit_final_tuned_model(X_train, y_train, specs[best], best)
    joblib.dump(model, out / "final_model.joblib")
    json.dump(params, open(out / "final_model_params.json", "w"), indent=2, default=str)

    # ---- Stage 3: thresholds from training-set OOF predictions
    thr = {"Youden": youden_threshold(y_train, oof[best])}
    for t in SENSITIVITY_TARGETS:
        thr[f"Sensitivity_{t:.2f}"] = threshold_for_target_sensitivity(y_train, oof[best], t)
    pd.DataFrame([{"Threshold_type": k, "Threshold": v} for k, v in thr.items()]).to_csv(out / "thresholds.csv",
                                                                                       index=False)

    # ---- Stage 4: score the fixed model on the hold-out and external cohorts
    sets = {"Development OOF": (y_train, oof[best]),
            "Internal hold-out": (hold[LABEL_COL].to_numpy(int), model.predict_proba(hold[features])[:, 1]),
            "External": (ext[LABEL_COL].to_numpy(int), model.predict_proba(ext[features])[:, 1])}
    perf = pd.DataFrame([{"Dataset": k, "Threshold_type": t, **evaluate(y, p, thr[t])}
                         for t in thr for k, (y, p) in sets.items()])
    perf.to_csv(out / "performance.csv", index=False)
    print(perf[perf.Threshold_type == OPERATING_THRESHOLD].round(3).to_string(index=False))

    json.dump({"selected_algorithm": best, "selected_features": features, "best_hyperparameters": params,
               "final_tuning_cv_auc": tune_auc, "thresholds": thr, "operating_threshold": OPERATING_THRESHOLD,
               "random_state": RANDOM_STATE, "outer_folds": OUTER_FOLDS, "outer_repeats": OUTER_REPEATS,
               "inner_folds": INNER_FOLDS, "final_tuning_folds": FINAL_TUNING_FOLDS,
               "optuna_trials": N_OPTUNA_TRIALS, "python": os.sys.version},
              open(out / "metadata.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
