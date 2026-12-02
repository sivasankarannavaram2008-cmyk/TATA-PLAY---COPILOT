## Part B — Churn Prediction You Can Trust

### 1. Problem Framing & Class Balance

| Framing Question | Value |
|---|---|
| Decision driven | _To be completed_ |
| Who acts & what changes | _To be completed_ |
| Exact target column | `churned` |
| Target type | Binary category (`1` = churned in April 2026, `0` = stayed) |
| Mistake costs | Missed churner (FN): INR 1,200; Needless retention offer (FP): INR 300 |

- **Class balance:** 514 of 2400 subscribers churned (21.42%).
- **Feature table:** 12 numeric features and 4 categorical features (`recency_days` missing for 76 subscribers).

### 2. Data Split Order & Leakage Discipline

Data usage order: (1) stratified 3-way split held out the 20% test set first, then split the remaining 80% into train (60%) and validation (20%); (2) all imputers, scalers, encoders, and 5-fold cross-validation grid searches were fitted on the training set only; (3) cost-optimal probability thresholds and final model selection were decided on the validation set only; (4) the test set was evaluated once at the end. No imputer, scaler, encoder, grid search, or threshold search ever saw any test rows.

| Split | Rows | Churners | Purpose |
|---|---:|---:|---|
| Train | 1440 | 308 | Fit preprocessors, models, and 5-fold GridSearchCV |
| Validation | 480 | 103 | Compare baselines, tune thresholds by cost, select model |
| Test | 480 | 103 | Single final evaluation after all choices are frozen |

#### Leakage Experiment (Validation Set, `RandomForestClassifier(n_estimators=100, random_state=42)`)

| Feature Set | Excluded Columns | Val Accuracy | Val Churn F1 |
|---|---|---:|---:|
| With leakage (`closure_request_logged`, `next_cycle_recharge_inr`) | None | 0.983 | 0.961 |
| Clean (16 pre-cutoff features) | `closure_request_logged`, `next_cycle_recharge_inr` | 0.823 | 0.514 |

### 3. Preprocessing Without Leakage

| Metric | Value |
|---|---:|
| Output columns after `ColumnTransformer` | 31 |
| Missing values remaining after transform | 0 |
| Learned median `age` (train imputer) | 38.0 |
| Learned mean `tenure_months` (train scaler) | 22.65 |
| Full-data mean `tenure_months` | 22.46 |

The train-scaler mean of `tenure_months` (22.65) differs from the full-data mean (22.46) because the `StandardScaler` was fitted strictly on the 1440 training rows rather than all 2400 rows, preventing validation and test distributions from leaking into feature scaling.

### 4. Baselines & Decision Tree Depth Sweep

| Model | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val Churn F1 |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline (always stays) | - | 0.785 | 0.000 | 0.000 | 0.000 |
| `LogisticRegression(max_iter=1000)` | - | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted `DecisionTreeClassifier` | 1.000 | - | - | - | 0.459 |
| Default `RandomForestClassifier(n_estimators=100)` | 1.000 | - | - | - | 0.514 |

| `max_depth` | Train Accuracy | Val Churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

### 5. Cross-Validated Grid Search (Train Set Only, 5-Fold `StratifiedKFold`)

| Model | Param Combinations | Total Fits | Best Params | Best Mean CV F1 | CV F1 Std |
|---|---:|---:|---|---:|---:|
| Logistic Regression | 5 | 25 | `{'clf__C': 100}` | 0.507 | 0.035 |
| Random Forest | 45 | 225 | `{'clf__max_depth': 8, 'clf__max_features': 5, 'clf__n_estimators': 100}` | 0.439 | 0.061 |

### 6. Validation Threshold Sweep & Model Selection

#### Random Forest Validation Cost Curve

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Val Cost (INR) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 141 | 236 | 5 | 98 | 0.293 | 0.951 | 0.449 | 76,800 |
| 0.15 | 209 | 168 | 11 | 92 | 0.354 | 0.893 | 0.507 | 63,600 |
| 0.20 | 251 | 126 | 15 | 88 | 0.411 | 0.854 | 0.555 | 55,800 |
| 0.25 | 284 | 93 | 22 | 81 | 0.466 | 0.786 | 0.585 | 54,300 |
| 0.30 | 308 | 69 | 27 | 76 | 0.524 | 0.738 | 0.613 | 53,100 |
| 0.35 | 325 | 52 | 36 | 67 | 0.563 | 0.650 | 0.604 | 58,800 |
| 0.40 | 339 | 38 | 39 | 64 | 0.627 | 0.621 | 0.624 | 58,200 |
| 0.45 | 349 | 28 | 48 | 55 | 0.663 | 0.534 | 0.591 | 66,000 |
| 0.50 | 361 | 16 | 59 | 44 | 0.733 | 0.427 | 0.540 | 75,600 |
| 0.55 | 366 | 11 | 72 | 31 | 0.738 | 0.301 | 0.428 | 89,700 |
| 0.60 | 374 | 3 | 83 | 20 | 0.870 | 0.194 | 0.317 | 100,500 |
| 0.65 | 376 | 1 | 89 | 14 | 0.933 | 0.136 | 0.237 | 107,100 |
| 0.70 | 377 | 0 | 91 | 12 | 1.000 | 0.117 | 0.209 | 109,200 |
| 0.75 | 377 | 0 | 99 | 4 | 1.000 | 0.039 | 0.075 | 118,800 |
| 0.80 | 377 | 0 | 102 | 1 | 1.000 | 0.010 | 0.019 | 122,400 |
| 0.85 | 377 | 0 | 102 | 1 | 1.000 | 0.010 | 0.019 | 122,400 |
| 0.90 | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |

#### Logistic Regression Validation Cost Curve

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Val Cost (INR) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 199 | 178 | 10 | 93 | 0.343 | 0.903 | 0.497 | 65,400 |
| 0.15 | 241 | 136 | 17 | 86 | 0.387 | 0.835 | 0.529 | 61,200 |
| 0.20 | 265 | 112 | 19 | 84 | 0.429 | 0.816 | 0.562 | 56,400 |
| 0.25 | 287 | 90 | 28 | 75 | 0.455 | 0.728 | 0.560 | 60,600 |
| 0.30 | 300 | 77 | 32 | 71 | 0.480 | 0.689 | 0.566 | 61,500 |
| 0.35 | 313 | 64 | 36 | 67 | 0.511 | 0.650 | 0.573 | 62,400 |
| 0.40 | 328 | 49 | 41 | 62 | 0.559 | 0.602 | 0.579 | 63,900 |
| 0.45 | 339 | 38 | 46 | 57 | 0.600 | 0.553 | 0.576 | 66,600 |
| 0.50 | 348 | 29 | 53 | 50 | 0.633 | 0.485 | 0.549 | 72,300 |
| 0.55 | 354 | 23 | 57 | 46 | 0.667 | 0.447 | 0.535 | 75,300 |
| 0.60 | 360 | 17 | 62 | 41 | 0.707 | 0.398 | 0.509 | 79,500 |
| 0.65 | 365 | 12 | 64 | 39 | 0.765 | 0.379 | 0.506 | 80,400 |
| 0.70 | 367 | 10 | 69 | 34 | 0.773 | 0.330 | 0.463 | 85,800 |
| 0.75 | 370 | 7 | 72 | 31 | 0.816 | 0.301 | 0.440 | 88,500 |
| 0.80 | 375 | 2 | 76 | 27 | 0.931 | 0.262 | 0.409 | 91,800 |
| 0.85 | 377 | 0 | 82 | 21 | 1.000 | 0.204 | 0.339 | 98,400 |
| 0.90 | 377 | 0 | 91 | 12 | 1.000 | 0.117 | 0.209 | 109,200 |

- **Validation-selected model:** `random_forest` (RF val best: threshold `0.30`, cost INR `53,100`; LR val best: threshold `0.20`, cost INR `56,400`).

#### Single Test-Set Evaluation (with Reference Policies)

| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No action | - | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer everybody | - | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| Tuned Random Forest | 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Tuned Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

### 7. Feature Explanations, Persistence & Scoring

#### Top-5 Random Forest Feature Importances

| Rank | Feature (`get_feature_names_out()`) | Importance |
|---:|---|---:|
| 1 | `num__support_calls_90d` | 0.1961 |
| 2 | `num__recency_days` | 0.0906 |
| 3 | `num__tenure_months` | 0.0818 |
| 4 | `num__n_success_6m` | 0.0786 |
| 5 | `num__hd_hours_per_week` | 0.0668 |

#### Logistic Regression Coefficient Signs

| Feature | Coefficient | Sign |
|---|---:|---|
| `num__support_calls_90d` | +1.0747 | positive |
| `num__tenure_months` | -0.5112 | negative |
| `num__n_failed_6m` | +0.2111 | positive |
| `num__recency_days` | +0.2727 | positive |
| `cat__auto_renew_No` | +0.2890 | positive |

- **Persistence & reload proof:** Saved `outputs/churn_model.joblib`, reloaded via `joblib.load`, and verified exact test-probability reproduction (`max_abs_diff = 0.0`).
- **Scored test file:** Wrote `outputs/test_scores.csv` (`480` rows, columns `subscriber_id, churn_probability, churned`).
