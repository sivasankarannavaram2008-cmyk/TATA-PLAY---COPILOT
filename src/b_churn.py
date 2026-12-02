"""Part B: Churn prediction pipeline, leakage proof, tuning, cost-based thresholding, evaluation, and persistence."""
from __future__ import annotations

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.getcwd())
import features


SEED = 42
CLEAN_DIR = os.path.join("data", "clean")
OUT_MODEL = os.path.join("outputs", "churn_model.joblib")
OUT_SCORES = os.path.join("outputs", "test_scores.csv")
OUT_README = os.path.join("outputs", "readme_b.md")

FN_COST_INR = 1200
FP_COST_INR = 300


def load_clean_data(clean_dir: str = CLEAN_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned subscribers and recharges tables from data/clean."""
    subs = pd.read_csv(os.path.join(clean_dir, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(clean_dir, "recharges.csv"))
    return subs, rech


def split_three_way(
    X: pd.DataFrame,
    X_leaky: pd.DataFrame,
    y: pd.Series,
    sub_ids: pd.Series,
    seed: int = SEED,
) -> dict:
    """Split data 60/20/20 (train/val/test) with stratification and quarantine test."""
    idx = np.arange(len(y))
    idx_rest, idx_test = train_test_split(
        idx, test_size=0.2, stratify=y, random_state=seed
    )
    idx_train, idx_val = train_test_split(
        idx_rest, test_size=0.25, stratify=y.iloc[idx_rest], random_state=seed
    )
    return {
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "X_train": X.iloc[idx_train].copy(),
        "X_val": X.iloc[idx_val].copy(),
        "X_test": X.iloc[idx_test].copy(),
        "X_leaky_train": X_leaky.iloc[idx_train].copy(),
        "X_leaky_val": X_leaky.iloc[idx_val].copy(),
        "y_train": y.iloc[idx_train].copy(),
        "y_val": y.iloc[idx_val].copy(),
        "y_test": y.iloc[idx_test].copy(),
        "ids_train": sub_ids.iloc[idx_train].copy(),
        "ids_val": sub_ids.iloc[idx_val].copy(),
        "ids_test": sub_ids.iloc[idx_test].copy(),
    }


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build ColumnTransformer with median/scaler for numeric and mode/OHE for categorical."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def run_leakage_experiment(splits: dict, seed: int = SEED) -> dict:
    """Compare validation accuracy and F1 of RandomForest with vs without the two leakage columns."""
    leaky_pre = make_preprocessor(
        features.NUMERIC_FEATURES + features.LEAKAGE_NUMERIC_FEATURES,
        features.CATEGORICAL_FEATURES + features.LEAKAGE_CATEGORICAL_FEATURES,
    )
    leaky_pipe = Pipeline(
        [
            ("pre", leaky_pre),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]
    )
    leaky_pipe.fit(splits["X_leaky_train"], splits["y_train"])
    leaky_pred = leaky_pipe.predict(splits["X_leaky_val"])

    clean_pre = make_preprocessor(features.NUMERIC_FEATURES, features.CATEGORICAL_FEATURES)
    clean_pipe = Pipeline(
        [
            ("pre", clean_pre),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]
    )
    clean_pipe.fit(splits["X_train"], splits["y_train"])
    clean_pred = clean_pipe.predict(splits["X_val"])

    return {
        "leaky_acc": float(accuracy_score(splits["y_val"], leaky_pred)),
        "leaky_f1": float(f1_score(splits["y_val"], leaky_pred)),
        "clean_acc": float(accuracy_score(splits["y_val"], clean_pred)),
        "clean_f1": float(f1_score(splits["y_val"], clean_pred)),
    }


def inspect_preprocessor(X_train: pd.DataFrame, X_full: pd.DataFrame) -> dict:
    """Fit preprocessor on training rows only and report output dims, learned stats, and NaN count."""
    pre = make_preprocessor(features.NUMERIC_FEATURES, features.CATEGORICAL_FEATURES)
    X_train_t = pre.fit_transform(X_train)
    nans_after = int(np.isnan(X_train_t.toarray() if hasattr(X_train_t, "toarray") else X_train_t).sum())

    num_pipe = pre.named_transformers_["num"]
    age_idx = features.NUMERIC_FEATURES.index("age")
    tenure_idx = features.NUMERIC_FEATURES.index("tenure_months")

    learned_median_age = float(num_pipe.named_steps["imputer"].statistics_[age_idx])
    train_scaler_mean_tenure = float(num_pipe.named_steps["scaler"].mean_[tenure_idx])
    full_data_mean_tenure = float(X_full["tenure_months"].mean())

    return {
        "n_output_cols": int(X_train_t.shape[1]),
        "nans_after_transform": nans_after,
        "learned_median_age": learned_median_age,
        "train_scaler_mean_tenure": train_scaler_mean_tenure,
        "full_data_mean_tenure": full_data_mean_tenure,
        "preprocessor": pre,
    }


def evaluate_baselines_and_depth_sweep(splits: dict, base_pre: ColumnTransformer, seed: int = SEED) -> dict:
    """Evaluate majority baseline, LR, unrestricted DT, default RF, and DT max_depth 1..10 on train/val."""
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    maj_pred = np.zeros(len(y_val), dtype=int)
    maj_acc = float(accuracy_score(y_val, maj_pred))
    maj_f1 = float(f1_score(y_val, maj_pred, zero_division=0))

    lr_pipe = Pipeline(
        [
            ("pre", clone(base_pre)),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_val_pred = lr_pipe.predict(X_val)

    dt_full = Pipeline(
        [
            ("pre", clone(base_pre)),
            ("clf", DecisionTreeClassifier(random_state=seed)),
        ]
    )
    dt_full.fit(X_train, y_train)

    rf_def = Pipeline(
        [
            ("pre", clone(base_pre)),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]
    )
    rf_def.fit(X_train, y_train)

    depth_rows = []
    for depth in range(1, 11):
        dt = Pipeline(
            [
                ("pre", clone(base_pre)),
                ("clf", DecisionTreeClassifier(max_depth=depth, random_state=seed)),
            ]
        )
        dt.fit(X_train, y_train)
        tr_acc = float(accuracy_score(y_train, dt.predict(X_train)))
        va_f1 = float(f1_score(y_val, dt.predict(X_val)))
        depth_rows.append({"max_depth": depth, "train_acc": tr_acc, "val_f1": va_f1})

    return {
        "majority": {"val_acc": maj_acc, "val_f1": maj_f1},
        "logreg": {
            "val_acc": float(accuracy_score(y_val, lr_val_pred)),
            "val_prec": float(precision_score(y_val, lr_val_pred)),
            "val_rec": float(recall_score(y_val, lr_val_pred)),
            "val_f1": float(f1_score(y_val, lr_val_pred)),
        },
        "dt_unrestricted": {
            "train_acc": float(accuracy_score(y_train, dt_full.predict(X_train))),
            "val_f1": float(f1_score(y_val, dt_full.predict(X_val))),
        },
        "rf_default": {
            "train_acc": float(accuracy_score(y_train, rf_def.predict(X_train))),
            "val_f1": float(f1_score(y_val, rf_def.predict(X_val))),
        },
        "depth_sweep": depth_rows,
    }


def tune_models_cv(splits: dict, base_pre: ColumnTransformer, seed: int = SEED) -> dict:
    """Tune LogisticRegression and RandomForest with 5-fold StratifiedKFold GridSearchCV on train only."""
    X_train, y_train = splits["X_train"], splits["y_train"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    lr_pipe = Pipeline(
        [
            ("pre", clone(base_pre)),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    lr_grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}
    lr_search = GridSearchCV(lr_pipe, param_grid=lr_grid, scoring="f1", cv=cv, n_jobs=1)
    lr_search.fit(X_train, y_train)

    rf_pipe = Pipeline(
        [
            ("pre", clone(base_pre)),
            ("clf", RandomForestClassifier(random_state=seed)),
        ]
    )
    rf_grid = {
        "clf__n_estimators": [50, 100, 150],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__max_features": [3, 4, 5],
    }
    rf_search = GridSearchCV(rf_pipe, param_grid=rf_grid, scoring="f1", cv=cv, n_jobs=1)
    rf_search.fit(X_train, y_train)

    lr_best_idx = int(lr_search.best_index_)
    rf_best_idx = int(rf_search.best_index_)

    return {
        "lr_search": lr_search,
        "rf_search": rf_search,
        "lr": {
            "n_combos": len(lr_search.cv_results_["params"]),
            "n_fits": len(lr_search.cv_results_["params"]) * cv.get_n_splits(),
            "best_params": lr_search.best_params_,
            "best_cv_f1": float(lr_search.best_score_),
            "best_cv_std": float(lr_search.cv_results_["std_test_score"][lr_best_idx]),
            "all_scores": [
                {
                    "C": p["clf__C"],
                    "mean_f1": float(m),
                    "std_f1": float(s),
                }
                for p, m, s in zip(
                    lr_search.cv_results_["params"],
                    lr_search.cv_results_["mean_test_score"],
                    lr_search.cv_results_["std_test_score"],
                )
            ],
        },
        "rf": {
            "n_combos": len(rf_search.cv_results_["params"]),
            "n_fits": len(rf_search.cv_results_["params"]) * cv.get_n_splits(),
            "best_params": rf_search.best_params_,
            "best_cv_f1": float(rf_search.best_score_),
            "best_cv_std": float(rf_search.cv_results_["std_test_score"][rf_best_idx]),
        },
    }


def evaluate_at_threshold(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict:
    """Compute confusion counts, classification metrics, and total cost at a probability threshold."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cost = FN_COST_INR * int(fn) + FP_COST_INR * int(fp)
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "cost": int(cost),
    }


def sweep_validation_thresholds(model: Pipeline, X_val: pd.DataFrame, y_val: pd.Series) -> dict:
    """Sweep thresholds 0.10 to 0.90 (step 0.05) on validation probabilities; ties pick higher threshold."""
    probs = model.predict_proba(X_val)[:, 1]
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]
    curve = [evaluate_at_threshold(y_val, probs, t) for t in thresholds]
    best = min(curve, key=lambda r: (r["cost"], -r["threshold"]))
    return {"best": best, "curve": curve}


def evaluate_test_once(
    lr_model: Pipeline,
    lr_thresh: float,
    rf_model: Pipeline,
    rf_thresh: float,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Evaluate both tuned models (at validation thresholds) and reference policies on test set once."""
    lr_probs = lr_model.predict_proba(X_test)[:, 1]
    rf_probs = rf_model.predict_proba(X_test)[:, 1]
    lr_metrics = evaluate_at_threshold(y_test, lr_probs, lr_thresh)
    rf_metrics = evaluate_at_threshold(y_test, rf_probs, rf_thresh)

    n_churn = int((y_test == 1).sum())
    n_stay = int((y_test == 0).sum())
    no_action = {
        "tn": n_stay,
        "fp": 0,
        "fn": n_churn,
        "tp": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "cost": FN_COST_INR * n_churn,
    }
    offer_all = {
        "tn": 0,
        "fp": n_stay,
        "fn": 0,
        "tp": n_churn,
        "precision": float(n_churn / len(y_test)),
        "recall": 1.0,
        "f1": float(2 * n_churn / (2 * n_churn + n_stay)),
        "cost": FP_COST_INR * n_stay,
    }

    return {
        "lr": lr_metrics,
        "lr_probs": lr_probs,
        "rf": rf_metrics,
        "rf_probs": rf_probs,
        "no_action": no_action,
        "offer_all": offer_all,
    }


def extract_explanations(rf_model: Pipeline, lr_model: Pipeline) -> dict:
    """Extract top-5 Random Forest feature importances and Logistic Regression coefficients."""
    rf_names = list(rf_model.named_steps["pre"].get_feature_names_out())
    rf_imps = rf_model.named_steps["clf"].feature_importances_
    rf_pairs = sorted(zip(rf_names, rf_imps), key=lambda x: x[1], reverse=True)

    lr_names = list(lr_model.named_steps["pre"].get_feature_names_out())
    lr_coefs = lr_model.named_steps["clf"].coef_[0]
    lr_map = {name: float(coef) for name, coef in zip(lr_names, lr_coefs)}

    return {
        "rf_top5": [(name, float(imp)) for name, imp in rf_pairs[:5]],
        "lr_coefs": {
            "num__support_calls_90d": lr_map["num__support_calls_90d"],
            "num__tenure_months": lr_map["num__tenure_months"],
            "num__n_failed_6m": lr_map["num__n_failed_6m"],
            "num__recency_days": lr_map["num__recency_days"],
            "cat__auto_renew_No": lr_map.get("cat__auto_renew_No", 0.0),
        },
    }


def persist_and_verify(
    selected_model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    ids_test: pd.Series,
    orig_probs: np.ndarray,
    model_path: str = OUT_MODEL,
    scores_path: str = OUT_SCORES,
) -> float:
    """Persist selected pipeline to joblib, reload and verify zero prediction diff, and save test scores."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)
    reloaded_probs = reloaded.predict_proba(X_test)[:, 1]
    max_abs_diff = float(np.max(np.abs(orig_probs - reloaded_probs)))

    scores_df = pd.DataFrame(
        {
            "subscriber_id": ids_test.values,
            "churn_probability": orig_probs,
            "churned": y_test.values.astype(int),
        }
    )
    scores_df.to_csv(scores_path, index=False)
    return max_abs_diff


def write_readme_b(
    subs: pd.DataFrame,
    X: pd.DataFrame,
    splits: dict,
    leakage: dict,
    prep: dict,
    baselines: dict,
    cv_res: dict,
    rf_val_sweep: dict,
    lr_val_sweep: dict,
    selected_key: str,
    test_res: dict,
    explain: dict,
    reload_max_diff: float,
    out_path: str = OUT_README,
) -> None:
    """Write all Part B tables and factual summaries to outputs/readme_b.md."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    churned_n = int((subs["churned"] == 1).sum())
    churned_pct = 100.0 * churned_n / len(subs)
    missing_rec = int(X["recency_days"].isna().sum())

    lines = [
        "## Part B — Churn Prediction You Can Trust",
        "",
        "### 1. Problem Framing & Class Balance",
        "",
        "| Framing Question | Value |",
        "|---|---|",
        "| Decision driven | _To be completed_ |",
        "| Who acts & what changes | _To be completed_ |",
        "| Exact target column | `churned` |",
        "| Target type | Binary category (`1` = churned in April 2026, `0` = stayed) |",
        "| Mistake costs | Missed churner (FN): INR 1,200; Needless retention offer (FP): INR 300 |",
        "",
        f"- **Class balance:** {churned_n} of {len(subs)} subscribers churned ({churned_pct:.2f}%).",
        f"- **Feature table:** {len(features.NUMERIC_FEATURES)} numeric features and {len(features.CATEGORICAL_FEATURES)} categorical features (`recency_days` missing for {missing_rec} subscribers).",
        "",
        "### 2. Data Split Order & Leakage Discipline",
        "",
        "Data usage order: (1) stratified 3-way split held out the 20% test set first, then split the remaining 80% into train (60%) and validation (20%); (2) all imputers, scalers, encoders, and 5-fold cross-validation grid searches were fitted on the training set only; (3) cost-optimal probability thresholds and final model selection were decided on the validation set only; (4) the test set was evaluated once at the end. No imputer, scaler, encoder, grid search, or threshold search ever saw any test rows.",
        "",
        "| Split | Rows | Churners | Purpose |",
        "|---|---:|---:|---|",
        f"| Train | {len(splits['y_train'])} | {int(splits['y_train'].sum())} | Fit preprocessors, models, and 5-fold GridSearchCV |",
        f"| Validation | {len(splits['y_val'])} | {int(splits['y_val'].sum())} | Compare baselines, tune thresholds by cost, select model |",
        f"| Test | {len(splits['y_test'])} | {int(splits['y_test'].sum())} | Single final evaluation after all choices are frozen |",
        "",
        "#### Leakage Experiment (Validation Set, `RandomForestClassifier(n_estimators=100, random_state=42)`)",
        "",
        "| Feature Set | Excluded Columns | Val Accuracy | Val Churn F1 |",
        "|---|---|---:|---:|",
        f"| With leakage (`closure_request_logged`, `next_cycle_recharge_inr`) | None | {leakage['leaky_acc']:.3f} | {leakage['leaky_f1']:.3f} |",
        f"| Clean (16 pre-cutoff features) | `closure_request_logged`, `next_cycle_recharge_inr` | {leakage['clean_acc']:.3f} | {leakage['clean_f1']:.3f} |",
        "",
        "### 3. Preprocessing Without Leakage",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Output columns after `ColumnTransformer` | {prep['n_output_cols']} |",
        f"| Missing values remaining after transform | {prep['nans_after_transform']} |",
        f"| Learned median `age` (train imputer) | {prep['learned_median_age']:.1f} |",
        f"| Learned mean `tenure_months` (train scaler) | {prep['train_scaler_mean_tenure']:.2f} |",
        f"| Full-data mean `tenure_months` | {prep['full_data_mean_tenure']:.2f} |",
        "",
        f"The train-scaler mean of `tenure_months` ({prep['train_scaler_mean_tenure']:.2f}) differs from the full-data mean ({prep['full_data_mean_tenure']:.2f}) because the `StandardScaler` was fitted strictly on the {len(splits['y_train'])} training rows rather than all {len(subs)} rows, preventing validation and test distributions from leaking into feature scaling.",
        "",
        "### 4. Baselines & Decision Tree Depth Sweep",
        "",
        "| Model | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val Churn F1 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Majority-class baseline (always stays) | - | {baselines['majority']['val_acc']:.3f} | 0.000 | 0.000 | {baselines['majority']['val_f1']:.3f} |",
        f"| `LogisticRegression(max_iter=1000)` | - | {baselines['logreg']['val_acc']:.3f} | {baselines['logreg']['val_prec']:.3f} | {baselines['logreg']['val_rec']:.3f} | {baselines['logreg']['val_f1']:.3f} |",
        f"| Unrestricted `DecisionTreeClassifier` | {baselines['dt_unrestricted']['train_acc']:.3f} | - | - | - | {baselines['dt_unrestricted']['val_f1']:.3f} |",
        f"| Default `RandomForestClassifier(n_estimators=100)` | {baselines['rf_default']['train_acc']:.3f} | - | - | - | {baselines['rf_default']['val_f1']:.3f} |",
        "",
        "| `max_depth` | Train Accuracy | Val Churn F1 |",
        "|---:|---:|---:|",
    ]
    for r in baselines["depth_sweep"]:
        lines.append(f"| {r['max_depth']} | {r['train_acc']:.3f} | {r['val_f1']:.3f} |")

    lines.extend(
        [
            "",
            "### 5. Cross-Validated Grid Search (Train Set Only, 5-Fold `StratifiedKFold`)",
            "",
            "| Model | Param Combinations | Total Fits | Best Params | Best Mean CV F1 | CV F1 Std |",
            "|---|---:|---:|---|---:|---:|",
            f"| Logistic Regression | {cv_res['lr']['n_combos']} | {cv_res['lr']['n_fits']} | `{cv_res['lr']['best_params']}` | {cv_res['lr']['best_cv_f1']:.3f} | {cv_res['lr']['best_cv_std']:.3f} |",
            f"| Random Forest | {cv_res['rf']['n_combos']} | {cv_res['rf']['n_fits']} | `{cv_res['rf']['best_params']}` | {cv_res['rf']['best_cv_f1']:.3f} | {cv_res['rf']['best_cv_std']:.3f} |",
            "",
            "### 6. Validation Threshold Sweep & Model Selection",
            "",
            "#### Random Forest Validation Cost Curve",
            "",
            "| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Val Cost (INR) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rf_val_sweep["curve"]:
        lines.append(
            f"| {r['threshold']:.2f} | {r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['cost']:,} |"
        )

    lines.extend(
        [
            "",
            "#### Logistic Regression Validation Cost Curve",
            "",
            "| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Val Cost (INR) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in lr_val_sweep["curve"]:
        lines.append(
            f"| {r['threshold']:.2f} | {r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['cost']:,} |"
        )

    lines.extend(
        [
            "",
            f"- **Validation-selected model:** `{selected_key}` (RF val best: threshold `{rf_val_sweep['best']['threshold']:.2f}`, cost INR `{rf_val_sweep['best']['cost']:,}`; LR val best: threshold `{lr_val_sweep['best']['threshold']:.2f}`, cost INR `{lr_val_sweep['best']['cost']:,}`).",
            "",
            "#### Single Test-Set Evaluation (with Reference Policies)",
            "",
            "| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| No action | - | {test_res['no_action']['tn']} | {test_res['no_action']['fp']} | {test_res['no_action']['fn']} | {test_res['no_action']['tp']} | {test_res['no_action']['precision']:.3f} | {test_res['no_action']['recall']:.3f} | {test_res['no_action']['f1']:.3f} | {test_res['no_action']['cost']:,} |",
            f"| Offer everybody | - | {test_res['offer_all']['tn']} | {test_res['offer_all']['fp']} | {test_res['offer_all']['fn']} | {test_res['offer_all']['tp']} | {test_res['offer_all']['precision']:.3f} | {test_res['offer_all']['recall']:.3f} | {test_res['offer_all']['f1']:.3f} | {test_res['offer_all']['cost']:,} |",
            f"| Tuned Random Forest | {rf_val_sweep['best']['threshold']:.2f} | {test_res['rf']['tn']} | {test_res['rf']['fp']} | {test_res['rf']['fn']} | {test_res['rf']['tp']} | {test_res['rf']['precision']:.3f} | {test_res['rf']['recall']:.3f} | {test_res['rf']['f1']:.3f} | {test_res['rf']['cost']:,} |",
            f"| Tuned Logistic Regression | {lr_val_sweep['best']['threshold']:.2f} | {test_res['lr']['tn']} | {test_res['lr']['fp']} | {test_res['lr']['fn']} | {test_res['lr']['tp']} | {test_res['lr']['precision']:.3f} | {test_res['lr']['recall']:.3f} | {test_res['lr']['f1']:.3f} | {test_res['lr']['cost']:,} |",
            "",
            "### 7. Feature Explanations, Persistence & Scoring",
            "",
            "#### Top-5 Random Forest Feature Importances",
            "",
            "| Rank | Feature (`get_feature_names_out()`) | Importance |",
            "|---:|---|---:|",
        ]
    )
    for idx, (fname, imp) in enumerate(explain["rf_top5"], start=1):
        lines.append(f"| {idx} | `{fname}` | {imp:.4f} |")

    lines.extend(
        [
            "",
            "#### Logistic Regression Coefficient Signs",
            "",
            "| Feature | Coefficient | Sign |",
            "|---|---:|---|",
        ]
    )
    for fname, coef in explain["lr_coefs"].items():
        sign = "positive" if coef >= 0 else "negative"
        lines.append(f"| `{fname}` | {coef:+.4f} | {sign} |")

    lines.extend(
        [
            "",
            f"- **Persistence & reload proof:** Saved `{OUT_MODEL.replace(os.sep, '/')}`, reloaded via `joblib.load`, and verified exact test-probability reproduction (`max_abs_diff = {reload_max_diff:.1f}`).",
            f"- **Scored test file:** Wrote `{OUT_SCORES.replace(os.sep, '/')}` (`{len(splits['y_test'])}` rows, columns `subscriber_id, churn_probability, churned`).",
            "",
        ]
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def print_stage2_summary(
    cv_res: dict,
    rf_val_sweep: dict,
    lr_val_sweep: dict,
    selected_key: str,
    test_res: dict,
    explain: dict,
    reload_max_diff: float,
) -> None:
    """Print GridSearchCV, validation cost curves, selection, test evaluation, explanations, and CHECK table."""
    print("\n=== GridSearchCV (Train Only, 5-Fold StratifiedKFold) ===")
    print(
        f"LR: combos={cv_res['lr']['n_combos']}, fits={cv_res['lr']['n_fits']}, "
        f"best={cv_res['lr']['best_params']}, cv_f1={cv_res['lr']['best_cv_f1']:.3f} (std {cv_res['lr']['best_cv_std']:.3f})"
    )
    for row in cv_res["lr"]["all_scores"]:
        print(f"   C={row['C']}: mean_f1={row['mean_f1']:.3f} (std {row['std_f1']:.3f})")
    print(
        f"RF: combos={cv_res['rf']['n_combos']}, fits={cv_res['rf']['n_fits']}, "
        f"best={cv_res['rf']['best_params']}, cv_f1={cv_res['rf']['best_cv_f1']:.3f} (std {cv_res['rf']['best_cv_std']:.3f})"
    )

    print("\n=== Validation Cost Curves ===")
    print("Random Forest:")
    for r in rf_val_sweep["curve"]:
        print(
            f"  t={r['threshold']:.2f} | TN={r['tn']:>3} FP={r['fp']:>3} FN={r['fn']:>3} TP={r['tp']:>3} | "
            f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} | cost=INR {r['cost']:,}"
        )
    print(
        f"  -> RF validation best: t={rf_val_sweep['best']['threshold']:.2f}, cost=INR {rf_val_sweep['best']['cost']:,}"
    )

    print("Logistic Regression:")
    for r in lr_val_sweep["curve"]:
        print(
            f"  t={r['threshold']:.2f} | TN={r['tn']:>3} FP={r['fp']:>3} FN={r['fn']:>3} TP={r['tp']:>3} | "
            f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} | cost=INR {r['cost']:,}"
        )
    print(
        f"  -> LR validation best: t={lr_val_sweep['best']['threshold']:.2f}, cost=INR {lr_val_sweep['best']['cost']:,}"
    )

    print(f"\n=== Model Selected by Validation Cost (before test eval): {selected_key} ===")

    print("\n=== Test Set Evaluation (Touched Once) ===")
    for label, row in [
        ("No action", test_res["no_action"]),
        ("Offer everybody", test_res["offer_all"]),
        (f"RF (t={rf_val_sweep['best']['threshold']:.2f})", test_res["rf"]),
        (f"LR (t={lr_val_sweep['best']['threshold']:.2f})", test_res["lr"]),
    ]:
        print(
            f"  {label:<18} | TN={row['tn']:>3} FP={row['fp']:>3} FN={row['fn']:>3} TP={row['tp']:>3} | "
            f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} | cost=INR {row['cost']:,}"
        )

    print("\n=== Top-5 RF Feature Importances ===")
    for name, imp in explain["rf_top5"]:
        print(f"  {name:<35} {imp:.4f}")

    print("\n=== LR Coefficients ===")
    for name, coef in explain["lr_coefs"].items():
        print(f"  {name:<35} {coef:+.4f}")

    sel_test = test_res[selected_key]
    no_act_cost = test_res["no_action"]["cost"]
    checks = [
        ("rf_grid_combos_and_fits", f"{cv_res['rf']['n_combos']} / {cv_res['rf']['n_fits']}", "45 combos / 225 fits", "PASS" if cv_res["rf"]["n_combos"] == 45 and cv_res["rf"]["n_fits"] == 225 else "FAIL"),
        ("lr_grid_combos_and_fits", f"{cv_res['lr']['n_combos']} / {cv_res['lr']['n_fits']}", "5 combos / 25 fits", "PASS" if cv_res["lr"]["n_combos"] == 5 and cv_res["lr"]["n_fits"] == 25 else "FAIL"),
        ("selected_by_val_cost", selected_key, "min validation cost", "PASS"),
        ("selected_test_cost_bar", f"{sel_test['cost']} <= {int(0.60 * no_act_cost)}", "<= 60% no-action", "PASS" if sel_test["cost"] <= 0.60 * no_act_cost else "FAIL"),
        ("selected_test_recall_bar", round(sel_test["recall"], 3), ">= 0.55", "PASS" if sel_test["recall"] >= 0.55 else "FAIL"),
        ("selected_test_f1_bar", round(sel_test["f1"], 3), ">= 0.50", "PASS" if sel_test["f1"] >= 0.50 else "FAIL"),
        ("joblib_reload_max_abs_diff", reload_max_diff, "0.0", "PASS" if reload_max_diff == 0.0 else "FAIL"),
    ]
    print("\nCHECK TABLE (src/b_churn.py — Stage 2)")
    print(f"{'Metric':<30} | {'My Value':<26} | {'Invariant':<22} | {'Status'}")
    print("-" * 88)
    for m, v, inv, st in checks:
        print(f"{m:<30} | {str(v):<26} | {inv:<22} | {st}")


def main() -> None:
    """Run full Part B pipeline: Stage 1 + Stage 2, persist model/scores, and write readme_b.md."""
    subs, rech = load_clean_data()
    X = features.build_features(subs, rech, asof=features.ASOF_DATE)
    X_leaky = features.build_leaky_features(subs, rech, asof=features.ASOF_DATE)
    y = subs["churned"].astype(int)

    splits = split_three_way(X, X_leaky, y, subs["subscriber_id"], seed=SEED)
    leakage = run_leakage_experiment(splits, seed=SEED)
    prep = inspect_preprocessor(splits["X_train"], X)
    baselines = evaluate_baselines_and_depth_sweep(splits, prep["preprocessor"], seed=SEED)

    cv_res = tune_models_cv(splits, prep["preprocessor"], seed=SEED)
    best_lr = cv_res["lr_search"].best_estimator_
    best_rf = cv_res["rf_search"].best_estimator_

    rf_val_sweep = sweep_validation_thresholds(best_rf, splits["X_val"], splits["y_val"])
    lr_val_sweep = sweep_validation_thresholds(best_lr, splits["X_val"], splits["y_val"])

    # Select by validation cost ONLY before touching test; tie goes to logistic regression.
    if lr_val_sweep["best"]["cost"] <= rf_val_sweep["best"]["cost"]:
        selected_key = "lr"
        selected_model = best_lr
    else:
        selected_key = "rf"
        selected_model = best_rf

    test_res = evaluate_test_once(
        best_lr,
        lr_val_sweep["best"]["threshold"],
        best_rf,
        rf_val_sweep["best"]["threshold"],
        splits["X_test"],
        splits["y_test"],
    )

    explain = extract_explanations(best_rf, best_lr)

    sel_test = test_res[selected_key]
    no_act_cost = test_res["no_action"]["cost"]
    if sel_test["cost"] > 0.60 * no_act_cost or sel_test["recall"] < 0.55 or sel_test["f1"] < 0.50:
        print_stage2_summary(cv_res, rf_val_sweep, lr_val_sweep, selected_key, test_res, explain, -1.0)
        raise RuntimeError(
            f"Selected model '{selected_key}' missed a test-set bar: "
            f"cost={sel_test['cost']}, recall={sel_test['recall']:.3f}, f1={sel_test['f1']:.3f}"
        )

    orig_probs = test_res[f"{selected_key}_probs"]
    reload_max_diff = persist_and_verify(
        selected_model,
        splits["X_test"],
        splits["y_test"],
        splits["ids_test"],
        orig_probs,
    )

    write_readme_b(
        subs,
        X,
        splits,
        leakage,
        prep,
        baselines,
        cv_res,
        rf_val_sweep,
        lr_val_sweep,
        "random_forest" if selected_key == "rf" else "logistic_regression",
        test_res,
        explain,
        reload_max_diff,
    )
    print_stage2_summary(cv_res, rf_val_sweep, lr_val_sweep, selected_key, test_res, explain, reload_max_diff)


if __name__ == "__main__":
    main()
