# Tata Play Subscriber Retention & Support Copilot

## Overview

This repo is a small internal tool for a subscriber experience team. It does three things: it cleans the subscriber and recharge exports, it predicts who is likely to cancel next month (and roughly how much revenue that puts at risk), and it helps the support desk deal with tickets and policy questions.

The project has four parts, and each one reads what the one before it saved. Part A builds a clean database. Part B trains a churn model on it. Part C groups subscribers into segments and estimates what they will spend next cycle. Part D is the language-model side. All the data is synthetic, and the Tata Play name is only there to give the problem a setting. Money is in INR.

Library versions used: Python 3.11.15, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, joblib 1.6.0.

## Reproduce

1. `python -m venv .venv`
2. Activate the virtual environment:
   - Windows: `.venv\Scripts\activate`
   - Mac/Linux: `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python src/a_clean.py`
6. `python src/a_sql.py`
7. `python checks/check_a.py`
8. `python src/b_churn.py`
9. `python checks/check_b.py`
10. `python src/c_segments.py`
11. `python checks/check_c.py`
12. `python src/d_demo_client.py`
13. `python src/d_classify.py`
14. `python src/d_extract.py`
15. `python src/d_rag.py`
16. `python copilot.py`
17. `python checks/check_d.py`

> **Notes:**
> - The first time you run `python src/d_rag.py` it downloads the `all-MiniLM-L6-v2` embedding model (about 90 MB, so you need an internet connection) and caches it for later runs.
> - By default every language-model call runs offline against `mock_llm.py`. If you set `LLM_MODE=live` and put `OPENROUTER_API_KEY` in an environment variable, `llm_client.py` switches to a real endpoint. Never put a key in the code, and keep any local key in a `.env` file that is listed in `.gitignore`.

## Part A

### Raw Data Audit

#### `subscribers.csv` — Shape: `2415` rows x `17` columns

| Column | Dtype | Missing Count | Missing % |
|---|---|---:|---:|
| `subscriber_id` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `plan_id` | `str` | 0 | 0.00% |
| `tenure_months` | `int64` | 0 | 0.00% |
| `age` | `float64` | 99 | 4.10% |
| `payment_mode` | `str` | 116 | 4.80% |
| `auto_renew` | `str` | 0 | 0.00% |
| `add_on_count` | `int64` | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `channels_watched` | `int64` | 0 | 0.00% |
| `support_calls_90d` | `int64` | 0 | 0.00% |
| `closure_request_logged` | `str` | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `churned` | `int64` | 0 | 0.00% |

#### `recharges.csv` — Shape: `13055` rows x `6` columns

| Column | Dtype | Missing Count | Missing % |
|---|---|---:|---:|
| `recharge_id` | `str` | 0 | 0.00% |
| `subscriber_id` | `str` | 0 | 0.00% |
| `recharge_date` | `str` | 0 | 0.00% |
| `amount_inr` | `str` | 0 | 0.00% |
| `status` | `str` | 0 | 0.00% |
| `channel` | `str` | 0 | 0.00% |

#### Raw Anomaly Summary

| Table | Metric | Value |
|---|---|---:|
| `subscribers.csv` | Total rows | 2415 |
| `subscribers.csv` | Exact duplicate rows | 15 |
| `subscribers.csv` | Distinct `subscriber_id` | 2400 |
| `subscribers.csv` | Blank `age` | 99 |
| `subscribers.csv` | `age` outside 10-100 | 6 |
| `subscribers.csv` | Blank `payment_mode` | 116 |
| `subscribers.csv` | Distinct raw `city` spellings | 22 |
| `subscribers.csv` | Distinct raw `auto_renew` spellings | 6 |
| `subscribers.csv` | Blank `next_cycle_recharge_inr` | 516 |
| `recharges.csv` | Total rows | 13055 |
| `recharges.csv` | Exact duplicate rows | 60 |
| `recharges.csv` | Distinct `recharge_id` | 12995 |
| `recharges.csv` | Non-numeric `amount_inr` values | 366 |
| `recharges.csv` | Distinct raw `status` spellings | 6 |
| `recharges.csv` | Orphan `subscriber_id` rows | 10 |

### Cleaning Rules & Per-Rule Change Counts

| Table | Rule | Rows / Values Changed |
|---|---|---:|
| `subscribers` | Remove exact duplicate rows | 15 rows removed |
| `subscribers` | Standardise `city` to 7 canonical cities | 892 values changed |
| `subscribers` | Standardise `auto_renew` to `Yes` / `No` | 695 values changed |
| `subscribers` | Set `age` outside 10-100 to missing (`NaN`) | 6 values nullified |
| `recharges` | Remove exact duplicate rows | 60 rows removed |
| `recharges` | Remove rows with non-existent `subscriber_id` | 10 rows removed |
| `recharges` | Lower-case `status` | 5099 values changed |
| `recharges` | Rebuild non-numeric `amount_inr` from `monthly_recharge_inr` | 364 values rebuilt |
| `recharges` | Parse `recharge_date` as ISO date | 12985 values parsed |

### Clean Table Summary

| Metric | Value |
|---|---|
| Clean `subscribers` rows | 2400 |
| City distribution | Mumbai: 524, Delhi: 436, Chennai: 391, Bengaluru: 386, Hyderabad: 262, Pune: 245, Kolkata: 156 |
| `auto_renew` distribution | No: 1355, Yes: 1045 |
| Remaining missing `age` | 104 |
| Remaining missing `payment_mode` | 114 |
| Churned subscribers | 514 (21.42%) |
| Clean `recharges` rows | 12985 |
| Recharges `status` distribution | success: 11442, failed: 1422, pending: 121 |
| Total successful recharge amount | INR 6,457,573 |

I did not fill any missing values in this part. Filling gaps happens inside the Part B pipeline, after the split, so nothing from the test rows can leak into the values used to fill them.

The raw recharge file had 366 amounts that were not plain numbers, but I only rebuilt 364. The other two were exact duplicate rows and had already been dropped in the de-duplication step.

### SQL Queries (`data/tataplay.db`)

#### Q1 — Revenue by Plan (Successful Recharges)

| Plan | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas `groupby` confirmation (`Premium`): total INR 1,471,199, avg INR 860.35, subscribers 339.

#### Q2 — Subscribers Who Never Successfully Recharged

| Metric | Value |
|---|---:|
| Total subscribers with no successful recharge | 76 |
| Of whom `tenure_months = 0` | 68 |

Why an INNER JOIN hides the 76 (Q2): an INNER JOIN only keeps subscribers who have at least one successful recharge row, so the 76 who never recharged successfully just vanish, with no error or warning. These are exactly the people the retention team needs to see.

#### Q3 — Subscriber Ranking Within City

| City | Count with `RANK() = 1` | Count with `ROW_NUMBER() = 1` |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata first four rows:

| Subscriber ID | Total (INR) | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

Top spender per city (Q3): I would use ROW_NUMBER(), because it always returns exactly one row per city. RANK() and DENSE_RANK() return every tied subscriber, so Kolkata would show two "top" spenders.

#### Q4 — Running Total for `TP00010`

| Recharge ID | Date | Amount (INR) | Running Total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

### Framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers get a retention offer before April. |
| Who acts, and what do they do differently? | The retention desk. They call or offer a deal to the flagged subscribers instead of waiting for a cancellation request. |
| Exact target column | churned |
| Number, category or absent? | A category: 1 if the subscriber cancelled in April 2026, 0 if not. |
| What does a wrong prediction cost? | Missing a churner costs INR 1,200. A needless offer costs INR 300. |

Around 21% of subscribers churn (514 of 2,400). A model that always says "stays" would be right about 78% of the time and still catch nobody, so accuracy alone is not a useful measure here.

- **Feature table:** 12 numeric features and 4 categorical features (`recency_days` missing for 76 subscribers).

### What each set is for

The training set is where I fit the models and the preprocessing. The validation set is where I compare models and pick the alert threshold. The test set is only touched once, at the very end, after every choice has been locked in.

| Split | Rows | Churners | Purpose |
|---|---:|---:|---|
| Train | 1440 | 308 | Fit preprocessors, models, and 5-fold GridSearchCV |
| Validation | 480 | 103 | Compare baselines, tune thresholds by cost, select model |
| Test | 480 | 103 | Single final evaluation after all choices are frozen |

### Leakage

| Feature Set | Excluded Columns | Val Accuracy | Val Churn F1 |
|---|---|---:|---:|
| With leakage (`closure_request_logged`, `next_cycle_recharge_inr`) | None | 0.983 | 0.961 |
| Clean (16 pre-cutoff features) | `closure_request_logged`, `next_cycle_recharge_inr` | 0.823 | 0.514 |

Two columns, closure_request_logged and next_cycle_recharge_inr, only get recorded after the subscriber has already left or the next cycle is over, so they would not exist at the time we need to make a prediction. With them the forest scores 0.983 accuracy and 0.961 F1; without them it scores 0.823 and 0.514. The high score just means the model is reading the answer, so nobody could actually use that model.

### Scaler mean

| Metric | Value |
|---|---|
| Output columns after `ColumnTransformer` | 31 |
| Missing values remaining after transform | 0 |
| Learned median `age` (train imputer) | 38.0 |
| Learned mean `tenure_months` (train scaler) | 22.65 |
| Full-data mean `tenure_months` | 22.46 |

The scaler learned a tenure mean of 22.65 months from the 1,440 training rows, while the mean over all 2,400 rows is 22.46. The two numbers differ because the scaler only sees the training rows, and that is what we want.

### Overfitting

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

An unrestricted tree and a default forest both reach 1.000 training accuracy, but their validation F1 is only about 0.46 and 0.51. In the depth sweep, training accuracy climbs from 0.815 to 0.957, while validation F1 peaks at 0.545 around depth 6 and then drops to 0.440. A tree picks the best split at each step without looking ahead, so if it is allowed to grow deep enough it ends up memorising individual subscribers. That is noise, and it does not repeat on new data.

### Which model is steadier

| Model | Param Combinations | Total Fits | Best Params | Best Mean CV F1 | CV F1 Std |
|---|---:|---:|---|---:|---:|
| Logistic Regression | 5 | 25 | `{'clf__C': 100}` | 0.507 | 0.035 |
| Random Forest | 45 | 225 | `{'clf__max_depth': 8, 'clf__max_features': 5, 'clf__n_estimators': 100}` | 0.439 | 0.061 |

Across the five folds, logistic regression had a CV F1 standard deviation of 0.035 and the forest had 0.061, so logistic regression is the steadier one. This matters because a model whose score jumps around between folds could look good or bad on a single split just by luck.

### Model choice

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

I picked the random forest, and I picked it using validation cost, not the test result. At its best threshold of 0.30 it cost INR 53,100 on validation, against INR 56,400 for logistic regression at 0.20. The gap is small and the cost curve is fairly flat, so I would not call this a strong win. On the test set logistic regression turned out a bit cheaper (INR 51,000 against 54,900), but I did not use that to decide. The forest has better precision and F1. Logistic regression is easier to explain to the retention desk, so it is a sensible fallback if explainability matters more.

### What the model learned

The forest's most important feature is support_calls_90d (about 0.20). Subscribers who keep phoning support are usually unhappy. recency_days comes next: a long gap since the last successful recharge often points to payment trouble or someone drifting away. tenure_months is third, and newer subscribers leave more often.

In logistic regression, support_calls_90d has a positive coefficient (+1.07), so more calls mean more risk. tenure_months is negative (-0.51), so longer-standing subscribers are safer. n_failed_6m is positive (+0.21), so failed payments push the risk up.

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

#### Single Test-Set Evaluation & Leakage-Free Order

This is the order I used the data in: (1) a stratified 3-way split, holding out the 20% test set first and then splitting the remaining 80% into train (60%) and validation (20%); (2) all imputers, scalers, encoders and the 5-fold grid searches were fitted on the training set only; (3) the cost-optimal thresholds and the final model choice were decided on the validation set only; (4) the test set was evaluated once, at the end. No imputer, scaler, encoder, grid search or threshold search ever saw a test row.

| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No action | - | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer everybody | - | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| Tuned Random Forest | 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Tuned Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

- **Persistence & reload proof:** Saved `outputs/churn_model.joblib`, reloaded via `joblib.load`, and verified exact test-probability reproduction (`max_abs_diff = 0.0`).
- **Scored test file:** Wrote `outputs/test_scores.csv` (`480` rows, columns `subscriber_id, churn_probability, churned`).

## Part C

### Choosing K

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

Inertia drops sharply up to K=4 and then flattens out, which is the elbow. Silhouette is nearly flat between K=3 and K=6 (about 0.34), and four segments give names a retention manager can actually use, so I chose K=4. K=2 has the best silhouette (0.420), but two broad groups are too coarse to act on. K=7 gives only a small gain in silhouette (0.364 against 0.340 at K=4) and would create too many segments for the retention team to treat differently.

Inertia can only go down as K grows, because an extra centroid always sits closer to somebody, so K=8 beats K=2 automatically. Silhouette is highest at K=2 because two big groups are easy to separate. Neither number picks K on its own, so I weighed both together with how usable the segments are.

### Segments

Cluster numbers (`segment_id`) are arbitrary labels assigned by K-means and have no order; only the profile means and the business segment names carry meaning.

| Segment ID | Segment Name | Size | Mean Tenure (mo) | Mean Hours/Wk | Mean Monthly Recharge (INR) | Churn Rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Budget Steady | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| 1 | Engaged Loyalists | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

Here are the segment names and the action for each:

| Segment | What they look like | Action |
|---|---|---|
| Budget Steady | Average tenure, low viewing, low recharge | Keep prices simple, offer an add-on pack gently |
| Engaged Loyalists | Long tenure, steady viewing, mid recharge | Offer an HD upgrade, protect the relationship |
| Premium | Highest recharge, heavy viewers, lowest churn (about 11%) | Priority service and fast technician visits |
| At-Risk | Newest subscribers, highest churn (about 33%) | Early outreach, auto-renew setup, a starter offer |

Take a new subscriber with 4 months of tenure, 15 hours a week and an INR 520 recharge. They land closest to At-Risk (distance 0.153), and the next closest is Budget Steady at 1.708. My hand calculation gives the same answer as kmeans.predict.

| Segment ID | Segment Name | Euclidean Distance |
|---:|---|---:|
| 3 | At-Risk | 0.1529 |
| 0 | Budget Steady | 1.7083 |
| 1 | Engaged Loyalists | 2.0937 |
| 2 | Premium | 3.1170 |

### Collinearity, Spend Model and Revenue at Risk

Correlation matrix:

| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
|---|---:|---:|---:|---:|
| `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
| `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
| `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
| `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |

Pairwise correlations:

| Feature 1 | Feature 2 | Correlation `r` | `abs(r) > 0.9` |
|---|---|---:|:---:|
| `hours_watched_per_week` | `hd_hours_per_week` | 0.979 | Yes |
| `hours_watched_per_week` | `sports_hours_per_week` | 0.947 | Yes |
| `hours_watched_per_week` | `channels_watched` | 0.938 | Yes |
| `hd_hours_per_week` | `sports_hours_per_week` | 0.927 | Yes |
| `hd_hours_per_week` | `channels_watched` | 0.921 | Yes |
| `sports_hours_per_week` | `channels_watched` | 0.891 | No |

Next-cycle spend models (`churned == 0`, Train: 1508, Test: 378):

| Model | Best Alpha | CV R2 (5-fold) | Test R2 | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| LinearRegression | - | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso coefficients (`alpha = 0.1`):

| Feature | Standardised Coefficient | Zeroed? |
|---|---:|:---:|
| `monthly_recharge_inr` | +269.6000 | No |
| `tenure_months` | +0.0000 | Yes |
| `hours_watched_per_week` | -0.0000 | Yes |
| `hd_hours_per_week` | +30.9803 | No |
| `sports_hours_per_week` | +23.8672 | No |
| `channels_watched` | +0.0000 | Yes |
| `support_calls_90d` | -0.9309 | No |

Lasso set tenure_months, hours_watched_per_week and channels_watched to exactly zero. The four viewing columns are almost copies of each other (correlations between 0.89 and 0.98), so once one of them is in the model the rest add very little. Lasso's penalty pushes the redundant ones to zero and keeps whichever carries the signal. Which one survives is partly down to chance, so a zero does not prove a feature is unimportant. tenure_months is not a viewing column, so its zero most likely means the other features already explain next-cycle spend.

Subsample stability (`hours_watched_per_week` coefficient across 5x 80% subsamples):

| Model | Std (`ddof=0`, Population) | Std (`ddof=1`, Sample) |
|---|---:|---:|
| `LinearRegression` | 1.9451 | 2.1747 |
| `Ridge(alpha=30)` | 0.8955 | 1.0012 |

Across five random 80% subsamples, the hours_watched_per_week coefficient for plain linear regression moved with a standard deviation of 1.945, against 0.896 for Ridge (alpha 30). When features are this correlated, a single coefficient is unstable and should not be read as "the effect of hours". Predictions are still fine, since test R2 is 0.993 for all three models. That R2 of about 0.993 is high mainly because monthly_recharge_inr is almost equal to next-cycle spend. Also, the spend model was trained on non-churners only (churned == 0) but is used to estimate spend for likely churners in the revenue-at-risk list, so those predictions are an extrapolation.

Top-15 revenue at risk (`outputs/retention_priority.csv` — total INR 8,716.53; actual churners: 12 / 15):

| Subscriber ID | Churn Prob | Pred Next Recharge (INR) | Revenue at Risk (INR) | Segment | Churned |
|---|---:|---:|---:|---|---:|
| TP00798 | 0.8176 | 973.55 | 796.00 | Premium | 1 |
| TP02346 | 0.7270 | 1012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.5828 | 1194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.5319 | 1298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.7046 | 908.66 | 640.20 | At-Risk | 1 |
| TP00453 | 0.5758 | 1037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.6887 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.6533 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.6572 | 784.09 | 515.33 | Engaged Loyalists | 1 |
| TP02317 | 0.4429 | 1116.04 | 494.27 | Premium | 1 |
| TP01548 | 0.3662 | 1320.75 | 483.71 | Premium | 0 |
| TP01015 | 0.4021 | 1195.13 | 480.60 | Premium | 0 |
| TP00834 | 0.6513 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.4435 | 1059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.7454 | 621.59 | 463.35 | Engaged Loyalists | 1 |

This priority list is built from test-set subscribers whose outcomes are already known. It shows how the method works; it is not a forward-looking evaluation.

## Part D

### Client and classifier

The client retries only on a 429, at most three times, waiting 0.05 seconds and doubling the wait each time. A 400, 401 or 404 is raised straight away, because retrying a bad request or a wrong address never helps. When a reply stops because it hit the token limit, the client records finish_reason "length". Setting LLM_MODE=live makes the same function use the real endpoint, with the key read from the OPENROUTER_API_KEY environment variable and never stored in the code.

| Demonstration | Observed Result |
|---|---|
| (a) Missing `Authorization` header / wrong URL | HTTP `401` / HTTP `404` (400 no-retry raised: `True`) |
| (b) `max_tokens=3` truncation | `finish_reason = "length"` (`"I am"`) |
| (c) Stateless single-turn vs multi-turn | Alone: `"I do not know your name."` / With history: `"Your name is Asha."` |
| (d) 30-call loop rate-limit recovery | `3` rate limits (429) recovered; `33` total `post` calls |

The four checks behaved as expected. A missing Authorization header gave 401 and a wrong address gave 404. With max_tokens set to 3 the reply was cut off and finished with "length". The model has no memory of its own: asked "What is my name?" on its own it said it did not know, but when the earlier turn was sent in the same list it answered "Your name is Asha." In a loop of 30 calls, three were rate limited and all three recovered, which made 33 post calls in total.

| Prompt | Readable Tickets | Valid Labels | Correct | Accuracy | 429s Recovered |
|---|---:|---:|---:|---:|---:|
| `weak` | 146 | 0 | 0 | 0.00% | 18 |
| `zero_shot` | 146 | 146 | 123 | 84.25% | 18 |
| `few_shot` | 146 | 146 | 142 | 97.26% | 18 |

#### Few-Shot Misclassified Tickets

| Ticket ID | True Category | Zero-Shot | Few-Shot | Text |
|---|---|---|---|---|
| T0041 | plan_change | billing | billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | signal | cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | signal | cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

The four tickets the few-shot prompt still gets wrong are T0041, T0094, T0110 and T0136. Each of them mentions two intents. T0041 talks about a recharge that went through and a plan move, T0094 about cancelling and a freezing picture, and T0110 and T0136 say "I do not want to cancel, but there is no signal". The mock works on keywords, so negation and a second topic confuse it. To fix this I would add a few mixed-intent examples to the few-shot set and tell the prompt that the label is what the customer is asking for right now, not every topic they mention.

Chain-of-thought prompting is worth the extra tokens when an answer needs several reasoning steps, such as a refund calculation or a conflict between two policies. Here the task is a single-label choice and few-shot examples already reach 97%, so extra reasoning would only add cost.

### Ticket extraction

| Input | Outcome | Field | Error Type |
|---|---|---|---|
| `urgency="3"` | coerced to 3 (int) | `urgency` | `none` |
| `urgency=9` | ValidationError | `urgency` | `less_than_equal` |
| `category="refund"` | ValidationError | `category` | `literal_error` |

Pydantic converted the string "3" for urgency into the integer 3 without any error. urgency=9 failed on the field urgency with error type less_than_equal, and category="refund" failed on the field category with error type literal_error.

| Metric | Count |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` after max retries | 4 |
| Rate limits (429) recovered | 23 |
| Valid records with `wants_refund = true` | 31 |
| Valid records with `subscriber_id = null` | 75 |

| Failure Category | Subtype | Count |
|---|---|---:|
| Not valid JSON | Chatty prose wrapper | 12 |
| Not valid JSON | Unreadable ticket (`...`) | 4 |
| Valid JSON breaking schema | `urgency = 7` (out of 1-5) | 6 |
| Valid JSON breaking schema | Invalid `category` | 10 |
| **Total first-attempt failures** | | **32** |

Of 150 tickets, 118 were valid on the first attempt, 28 became valid after one retry, and 4 went to manual_review. That makes 32 first-attempt failures: sixteen replies were not valid JSON (12 wrapped in chatty prose and 4 for the unreadable tickets) and sixteen were valid JSON that broke the schema (6 with urgency 7 and 10 with a category outside the list). Twenty-three rate-limited responses were recovered. Among the 146 valid records, 31 have wants_refund true and 75 have no subscriber ID.

The four manual_review tickets contain only "...", so no retry can fix them. In production I would send them to a human queue with the ticket ID and the failure reason, and I would never drop them or guess a record. I would also watch the manual_review rate, because a sudden rise usually means a broken feed or a prompt that has drifted.

### RAG and Copilot

#### Retrieval and policy assistant

I cut the five policy files into 13 chunks of 400 characters with a 60 character overlap: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2. I used SentenceTransformerEmbeddingFunction with all-MiniLM-L6-v2 and a cosine collection, and I took similarity as 1 minus distance.

| Policy File | Chunks (`size=400, overlap=60`) |
|---|---:|
| `cancellation_policy.txt` | 2 |
| `plan_change_policy.txt` | 3 |
| `recharge_and_refund_policy.txt` | 3 |
| `retention_offers_policy.txt` | 3 |
| `technical_support_policy.txt` | 2 |
| **Total** | **13** |

The correct file was in the top 3 for all 12 answerable questions, and it was the top result for all 12. Top-1 similarity ran from 0.334 to 0.637 (mean 0.514). The four unanswerable questions scored 0.069, -0.047, 0.295 and 0.304. A keyword baseline got only 9 of 12 right at top 1.

| Metric | Value |
|---|---|
| Answerable top-3 file hits | 12 / 12 |
| Answerable top-1 file hits | 12 / 12 |
| Answerable top-1 similarity range | 0.334 to 0.637 (mean 0.514) |
| Unanswerable top-1 similarities | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline top-1 accuracy | 9 / 12 |
| Computed midpoint threshold | 0.3188 (margin / window width: 0.0303) |
| Grounded answers containing expected fact | 12 / 12 |
| Unanswerable questions returning exact fallback | 4 / 4 |
| Distinct ungrounded answers across 16 questions | 1 ("As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.") |

Embeddings match on meaning, so "top-up money deducted" finds the refund policy even though the two share very few words, whereas the keyword baseline needs the same words to appear. The unanswerable question that comes closest to looking answerable is the roaming one (0.304). It sounds like a service question and uses app and mobile wording, but no policy covers it.

The rejection threshold is 0.319, the midpoint between 0.304 and 0.334. That window is only 0.030 wide, so the margin is thin, and a different embedding build could push a borderline question across it. Nothing flipped in my run.

With the grounded prompt, all 12 answerable questions returned an answer containing the expected fact, and all 4 unanswerable ones got the fallback sentence. With the ungrounded prompt, every question got the same confident, made-up answer.

| Chunk Config | Total Chunks | Expected Fact in Top-3 Chunks | Grounded Answer Contains Fact |
|---|---:|---:|---:|
| `size=400, overlap=60` | 13 | 12 / 12 | 12 / 12 |
| `size=200, overlap=30` | 25 | 11 / 12 | 8 / 12 |

With 200 character chunks (30 overlap) there were 25 chunks. The expected fact was in the top 3 for 11 of 12 questions, and 8 of 12 grounded answers contained it, compared with 12 of 12 at 400/60. Smaller chunks more often split a sentence from the fact it states, so the top 3 can contain the right topic without the actual answer.

#### Retention copilot

All 15 briefs passed Pydantic validation and my consistency checks, and re-scoring with the saved model matched the file exactly (difference 0.0). 14 are High and 1 is Medium. By action: 4 get an auto-renew setup call with a 7 day grace, 4 get a 15 percent loyalty discount, 6 get a free add-on pack for 2 months, and 1 gets no offer. Every brief cites retention_offers_policy.txt.

The rule I used, checked against each subscriber's own values:

| Condition | Offer | Subscribers |
|---|---|---|
| High, 3 or more failed recharges | Setup call and 7 day grace | TP00798, TP02346, TP00188, TP02113 |
| High, tenure 12 months or more | Loyalty discount of 15 percent | TP02228, TP00923, TP02317, TP01015 |
| High, tenure under 12 months | Free add-on pack for 2 months | TP00986, TP00453, TP00061, TP01620, TP00834, TP00447 |
| Medium or Low | No offer | TP01548 |

| Subscriber ID | Prob | Risk Band | Tenure (mo) | Failed (6m) | Segment | Recommended Action | Policy Source |
|---|---:|---|---:|---:|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Premium | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| TP02346 | 0.7270 | High | 52 | 4 | Premium | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| TP02228 | 0.5828 | High | 22 | 1 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| TP00923 | 0.5319 | High | 46 | 1 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| TP00986 | 0.7046 | High | 0 | 0 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP00453 | 0.5758 | High | 6 | 1 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP00061 | 0.6887 | High | 0 | 0 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP01620 | 0.6533 | High | 5 | 1 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP00188 | 0.6572 | High | 38 | 3 | Engaged Loyalists | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| TP02317 | 0.4429 | High | 34 | 2 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| TP01548 | 0.3662 | Medium | 34 | 2 | Premium | No retention offer applies; keep monitoring the account. | `retention_offers_policy.txt` |
| TP01015 | 0.4021 | High | 16 | 2 | Premium | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| TP00834 | 0.6513 | High | 10 | 2 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP00447 | 0.4435 | High | 1 | 0 | At-Risk | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| TP02113 | 0.7454 | High | 50 | 3 | Engaged Loyalists | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |

TP01015 has a probability of 0.4021, only 0.002 above the High cut-off of 0.40. On another library build it could drop to Medium, which would make the counts 13 High and 2 Medium and remove one discount.

## Limitations and Next Steps

All the data is synthetic and comes from a script, so the patterns are cleaner than in real subscriber data and these scores would not carry over to production.

Everything comes from a single time window, October 2025 to March 2026, with April as the label. I never tested how the model behaves on a later month.

The language model here is a deterministic mock that answers by fixed rules, so the classifier, extraction and brief results say little about how a real hosted model would behave. The LLM_MODE=live switch exists, but I never ran it.

The top-15 revenue-at-risk list uses test-set subscribers whose outcomes are already known, so it only demonstrates the method and is not a forward-looking evaluation.

The retrieval threshold sits in a window of only 0.030 between the highest unanswerable and the lowest answerable question, and there were just 16 questions in total, so it could easily misfire on new ones.

The Ridge spend model was trained on a different split from the churn model, so some of the 480 test subscribers may have been in its training rows.

The validation cost curve is nearly flat, so picking the random forest over logistic regression was only a weak win, and on the test set logistic regression was slightly cheaper.

Next steps: run a real hosted model through LLM_MODE=live and compare it with the mock, switch to a time-based split instead of a random one, build a bigger set of policy questions to calibrate the threshold, and keep an eye on the manual_review rate in production.
