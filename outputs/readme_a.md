## Part A — Data Foundation: Audit, Clean, Store, Query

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

No missing values were filled in Part A because imputation belongs inside the Part B pipeline, after the split, so no test row can influence it (`age`, `payment_mode`, and `next_cycle_recharge_inr` remain missing).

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

Raw `recharges.csv` contained 366 non-numeric `amount_inr` values, whereas 364 were rebuilt because 2 of those non-numeric rows were exact duplicates removed during deduplication (and 0 were orphan rows).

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

#### Q4 — Running Total for `TP00010`

| Recharge ID | Date | Amount (INR) | Running Total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |
