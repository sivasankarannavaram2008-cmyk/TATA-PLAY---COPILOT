## Part C — Segments, Spend Model and Revenue at Risk

### 1. K-Means Sweep (`K = 2..8`)

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

### 2. Segment Profiles (`K = 4`)

Cluster numbers (`segment_id`) are arbitrary unordered labels assigned by K-means; only the profile means and business segment names carry meaning.

| Segment ID | Segment Name | Size | Mean Tenure (mo) | Mean Hours/Wk | Mean Monthly Recharge (INR) | Churn Rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Budget Steady | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| 1 | Engaged Loyalists | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

#### Manual Assignment Verification (`tenure=4`, `hours=15`, `monthly_recharge=520`)

- Scaled vector: `[-1.2063, -0.3226, -0.1429]`
- Nearest centroid by hand: `At-Risk` (cluster `3`, distance `0.1529`; second nearest `1.7083`).
- `kmeans.predict` returned cluster `3` (agrees: `True`).

| Segment ID | Segment Name | Euclidean Distance |
|---:|---|---:|
| 3 | At-Risk | 0.1529 |
| 0 | Budget Steady | 1.7083 |
| 1 | Engaged Loyalists | 2.0937 |
| 2 | Premium | 3.1170 |

### 3. Collinearity Among Viewing Features

Correlation matrix:

| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
|---|---:|---:|---:|---:|
| `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
| `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
| `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
| `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |

Pairwise correlations:

| Feature 1 | Feature 2 | Correlation `r` | `|r| > 0.9` |
|---|---|---:|:---:|
| `hours_watched_per_week` | `hd_hours_per_week` | 0.979 | Yes |
| `hours_watched_per_week` | `sports_hours_per_week` | 0.947 | Yes |
| `hours_watched_per_week` | `channels_watched` | 0.938 | Yes |
| `hd_hours_per_week` | `sports_hours_per_week` | 0.927 | Yes |
| `hd_hours_per_week` | `channels_watched` | 0.921 | Yes |
| `sports_hours_per_week` | `channels_watched` | 0.891 | No |

### 4. Next-Cycle Spend Models (`churned == 0`, Train: 1508, Test: 378)

| Model | Best Alpha | CV R2 (5-fold) | Test R2 | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| LinearRegression | - | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

#### Lasso Coefficients (`alpha = 0.1`)

| Feature | Standardised Coefficient | Zeroed? |
|---|---:|:---:|
| `monthly_recharge_inr` | +269.6000 | No |
| `tenure_months` | +0.0000 | Yes |
| `hours_watched_per_week` | -0.0000 | Yes |
| `hd_hours_per_week` | +30.9803 | No |
| `sports_hours_per_week` | +23.8672 | No |
| `channels_watched` | +0.0000 | Yes |
| `support_calls_90d` | -0.9309 | No |

#### Subsample Stability (`hours_watched_per_week` Coefficient Across 5x 80% Subsamples)

| Model | Std (`ddof=0`, Population) | Std (`ddof=1`, Sample) |
|---|---:|---:|
| `LinearRegression` | 1.9451 | 2.1747 |
| `Ridge(alpha=30)` | 0.8955 | 1.0012 |

### 5. Top-15 Revenue at Risk (`outputs/retention_priority.csv`)

This priority list is built from test-set subscribers whose churn outcome is already known, so it illustrates the ranking method and is not a forward-looking evaluation.

- **Top-15 total revenue at risk:** INR 8,716.53
- **Actual churners among top 15:** 12 / 15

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
