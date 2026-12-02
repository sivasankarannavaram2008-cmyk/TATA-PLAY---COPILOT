"""Part C: K-means segmentation, collinearity, spend models (Ridge/Lasso), stability, and revenue at risk."""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42
FINAL_K = 4
CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
COLLINEAR_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

CLEAN_SUBS_PATH = os.path.join("data", "clean", "subscribers.csv")
TEST_SCORES_PATH = os.path.join("outputs", "test_scores.csv")
OUT_SEGMENTS = os.path.join("outputs", "segments.csv")
OUT_PRIORITY = os.path.join("outputs", "retention_priority.csv")
OUT_METRICS_JSON = os.path.join("outputs", "part_c_metrics.json")
OUT_README_C = os.path.join("outputs", "readme_c.md")


def load_inputs(
    subs_path: str = CLEAN_SUBS_PATH,
    scores_path: str = TEST_SCORES_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned subscribers and Part B test scores."""
    subs = pd.read_csv(subs_path)
    test_scores = pd.read_csv(scores_path)
    return subs, test_scores


def sweep_kmeans(
    subs: pd.DataFrame,
    k_values: range = range(2, 9),
    seed: int = SEED,
) -> tuple[list[dict], StandardScaler, np.ndarray]:
    """Standardise the three clustering features and fit KMeans for K in 2..8."""
    X_raw = subs[CLUSTER_FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    sweep_rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        sweep_rows.append(
            {
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": sil,
            }
        )
    return sweep_rows, scaler, X_scaled


def profile_and_name_clusters(
    subs: pd.DataFrame,
    X_scaled: np.ndarray,
    k: int = FINAL_K,
    seed: int = SEED,
) -> tuple[KMeans, np.ndarray, list[dict], dict[int, str]]:
    """Fit KMeans at FINAL_K, profile clusters using churned post-hoc only, and assign distinct names."""
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X_scaled)

    tmp = subs[CLUSTER_FEATURES + ["churned"]].copy()
    tmp["segment_id"] = labels

    profiles = []
    for cid in range(k):
        sub_c = tmp.loc[tmp["segment_id"] == cid]
        profiles.append(
            {
                "segment_id": int(cid),
                "size": int(len(sub_c)),
                "mean_tenure_months": float(sub_c["tenure_months"].mean()),
                "mean_hours_per_week": float(sub_c["hours_watched_per_week"].mean()),
                "mean_monthly_recharge_inr": float(sub_c["monthly_recharge_inr"].mean()),
                "churn_rate": float(sub_c["churned"].mean()),
            }
        )

    premium_id = max(profiles, key=lambda p: p["mean_monthly_recharge_inr"])["segment_id"]
    at_risk_id = max(profiles, key=lambda p: p["churn_rate"])["segment_id"]
    if premium_id == at_risk_id:
        raise AssertionError("Premium and At-Risk mapped to the same cluster.")

    remaining = [p for p in profiles if p["segment_id"] not in (premium_id, at_risk_id)]
    remaining_sorted = sorted(remaining, key=lambda p: p["mean_hours_per_week"], reverse=True)

    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
    }
    if len(remaining_sorted) >= 2:
        name_map[remaining_sorted[0]["segment_id"]] = "Engaged Loyalists"
        name_map[remaining_sorted[1]["segment_id"]] = "Budget Steady"
        for idx, extra in enumerate(remaining_sorted[2:], start=3):
            name_map[extra["segment_id"]] = f"Segment {idx}"
    elif len(remaining_sorted) == 1:
        name_map[remaining_sorted[0]["segment_id"]] = "Core Regulars"

    for p in profiles:
        p["segment_name"] = name_map[p["segment_id"]]

    return km, labels, profiles, name_map


def assign_new_subscriber_by_hand(
    scaler: StandardScaler,
    km: KMeans,
    name_map: dict[int, str],
    tenure_months: float = 4.0,
    hours_per_week: float = 15.0,
    monthly_recharge_inr: float = 520.0,
) -> dict:
    """Scale a new subscriber manually, compute Euclidean distance to every centroid, and verify kmeans.predict."""
    raw_vec = np.array([tenure_months, hours_per_week, monthly_recharge_inr], dtype=float)
    scaled_vec = (raw_vec - scaler.mean_) / scaler.scale_

    distances = []
    for cid, center in enumerate(km.cluster_centers_):
        dist = float(np.linalg.norm(scaled_vec - center))
        distances.append(
            {
                "segment_id": int(cid),
                "segment_name": name_map[int(cid)],
                "distance": dist,
            }
        )
    distances_sorted = sorted(distances, key=lambda d: d["distance"])
    hand_cid = distances_sorted[0]["segment_id"]
    predict_cid = int(km.predict(scaled_vec.reshape(1, -1))[0])
    if hand_cid != predict_cid:
        raise AssertionError(f"Hand assignment ({hand_cid}) disagrees with kmeans.predict ({predict_cid}).")

    return {
        "input": {
            "tenure_months": tenure_months,
            "hours_per_week": hours_per_week,
            "monthly_recharge_inr": monthly_recharge_inr,
        },
        "scaled_vector": [float(v) for v in scaled_vec],
        "distances": distances_sorted,
        "nearest_segment_id": hand_cid,
        "nearest_segment_name": distances_sorted[0]["segment_name"],
        "nearest_distance": distances_sorted[0]["distance"],
        "second_nearest_distance": distances_sorted[1]["distance"],
        "kmeans_predict_id": predict_cid,
        "agrees_with_predict": hand_cid == predict_cid,
    }


def save_segments_csv(
    subs: pd.DataFrame,
    labels: np.ndarray,
    name_map: dict[int, str],
    out_path: str = OUT_SEGMENTS,
) -> pd.DataFrame:
    """Save subscriber_id, segment_id, and segment_name for all 2,400 subscribers."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    seg_df = pd.DataFrame(
        {
            "subscriber_id": subs["subscriber_id"].values,
            "segment_id": labels.astype(int),
            "segment_name": [name_map[int(cid)] for cid in labels],
        }
    )
    seg_df.to_csv(out_path, index=False)
    return seg_df


def compute_collinearity(subs: pd.DataFrame) -> dict:
    """Compute the 4x4 viewing-feature correlation matrix and pairs with |r| > 0.9."""
    corr_df = subs[COLLINEAR_COLS].corr()
    pairs = []
    for i in range(len(COLLINEAR_COLS)):
        for j in range(i + 1, len(COLLINEAR_COLS)):
            c1, c2 = COLLINEAR_COLS[i], COLLINEAR_COLS[j]
            r = float(corr_df.loc[c1, c2])
            pairs.append({"col1": c1, "col2": c2, "corr": r, "abs_gt_0_9": abs(r) > 0.9})
    high_pairs = [p for p in pairs if p["abs_gt_0_9"]]
    return {
        "matrix": corr_df.to_dict(),
        "pairs": pairs,
        "high_pairs": high_pairs,
    }


def fit_spend_models(subs: pd.DataFrame, seed: int = SEED) -> dict:
    """Fit LinearRegression, Ridge, and Lasso spend pipelines on churned == 0 rows."""
    non_churn = subs.loc[subs["churned"] == 0].copy()
    X = non_churn[SPEND_FEATURES]
    y = non_churn["next_cycle_recharge_inr"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    lr_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    lr_cv_r2 = float(cross_val_score(lr_pipe, X_train, y_train, cv=5, scoring="r2").mean())
    lr_pipe.fit(X_train, y_train)

    ridge_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": ALPHAS},
        cv=5,
        scoring="r2",
        n_jobs=1,
    )
    ridge_gs.fit(X_train, y_train)

    lasso_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": ALPHAS},
        cv=5,
        scoring="r2",
        n_jobs=1,
    )
    lasso_gs.fit(X_train, y_train)

    def eval_reg(pipe: Pipeline, best_alpha, cv_r2: float) -> dict:
        """Compute test R2, MAE, and RMSE for a fitted regression pipeline."""
        preds = pipe.predict(X_test)
        return {
            "best_alpha": best_alpha,
            "cv_r2": float(cv_r2),
            "test_r2": float(r2_score(y_test, preds)),
            "test_mae": float(mean_absolute_error(y_test, preds)),
            "test_rmse": float(root_mean_squared_error(y_test, preds)),
        }

    lasso_best = lasso_gs.best_estimator_
    lasso_coefs = {
        feat: float(coef)
        for feat, coef in zip(SPEND_FEATURES, lasso_best.named_steps["reg"].coef_)
    }
    lasso_zero = [feat for feat, coef in lasso_coefs.items() if coef == 0.0]

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "X_train": X_train,
        "y_train": y_train,
        "ridge_best_estimator": ridge_gs.best_estimator_,
        "models": {
            "LinearRegression": eval_reg(lr_pipe, None, lr_cv_r2),
            "Ridge": eval_reg(ridge_gs.best_estimator_, float(ridge_gs.best_params_["reg__alpha"]), ridge_gs.best_score_),
            "Lasso": eval_reg(lasso_best, float(lasso_gs.best_params_["reg__alpha"]), lasso_gs.best_score_),
        },
        "lasso_coefs": lasso_coefs,
        "lasso_zero_features": lasso_zero,
    }


def run_stability_experiment(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Measure coefficient stability of hours_watched_per_week over five 80% training subsamples."""
    hours_idx = SPEND_FEATURES.index("hours_watched_per_week")
    lr_coefs, ridge_coefs = [], []

    for k in range(5):
        sample = X_train.sample(frac=0.8, random_state=k)
        y_sample = y_train.loc[sample.index]

        lr_p = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
        lr_p.fit(sample, y_sample)
        lr_coefs.append(float(lr_p.named_steps["reg"].coef_[hours_idx]))

        rg_p = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))])
        rg_p.fit(sample, y_sample)
        ridge_coefs.append(float(rg_p.named_steps["reg"].coef_[hours_idx]))

    return {
        "lr_coefs": lr_coefs,
        "ridge_coefs": ridge_coefs,
        "lr_std_ddof0": float(np.std(lr_coefs, ddof=0)),
        "lr_std_ddof1": float(np.std(lr_coefs, ddof=1)),
        "ridge_std_ddof0": float(np.std(ridge_coefs, ddof=0)),
        "ridge_std_ddof1": float(np.std(ridge_coefs, ddof=1)),
    }


def build_retention_priority(
    subs: pd.DataFrame,
    test_scores: pd.DataFrame,
    seg_df: pd.DataFrame,
    ridge_pipe: Pipeline,
    out_path: str = OUT_PRIORITY,
) -> dict:
    """Predict next-cycle recharge for all 480 test rows and save top 15 by revenue at risk."""
    merged = (
        test_scores[["subscriber_id", "churn_probability", "churned"]]
        .merge(subs[["subscriber_id"] + SPEND_FEATURES], on="subscriber_id", how="inner")
        .merge(seg_df[["subscriber_id", "segment_name"]], on="subscriber_id", how="inner")
    )
    if len(merged) != len(test_scores):
        raise AssertionError(f"Expected {len(test_scores)} merged test rows, got {len(merged)}.")
    if merged[SPEND_FEATURES].isna().any().any():
        raise AssertionError("NaN values found in the 7 spend features for test subscribers.")

    merged["predicted_next_recharge_inr"] = ridge_pipe.predict(merged[SPEND_FEATURES])
    merged["revenue_at_risk_inr"] = (
        merged["churn_probability"] * merged["predicted_next_recharge_inr"]
    )
    merged = merged.sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)

    cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top15 = merged[cols].head(15).copy()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    top15.to_csv(out_path, index=False)

    return {
        "top15": top15,
        "sum_revenue_at_risk": float(top15["revenue_at_risk_inr"].sum()),
        "n_churned": int((top15["churned"] == 1).sum()),
    }


def save_metrics_json(
    sweep_rows: list[dict],
    profiles: list[dict],
    hand_res: dict,
    collinearity: dict,
    spend_res: dict,
    stability: dict,
    priority_res: dict,
    out_path: str = OUT_METRICS_JSON,
) -> None:
    """Save complete Part C metrics to outputs/part_c_metrics.json."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "final_k": FINAL_K,
        "kmeans_sweep": sweep_rows,
        "profiles": profiles,
        "hand_assignment": hand_res,
        "collinearity": collinearity,
        "spend": {
            "n_train": spend_res["n_train"],
            "n_test": spend_res["n_test"],
            "models": spend_res["models"],
            "lasso_coefs": spend_res["lasso_coefs"],
            "lasso_zero_features": spend_res["lasso_zero_features"],
        },
        "stability": stability,
        "priority": {
            "n_rows": len(priority_res["top15"]),
            "sum_revenue_at_risk": priority_res["sum_revenue_at_risk"],
            "n_churned": priority_res["n_churned"],
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_readme_c(
    sweep_rows: list[dict],
    profiles: list[dict],
    hand_res: dict,
    collinearity: dict,
    spend_res: dict,
    stability: dict,
    priority_res: dict,
    out_path: str = OUT_README_C,
) -> None:
    """Write all Part C Stage 1 and Stage 2 tables to outputs/readme_c.md."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lines = [
        "## Part C — Segments, Spend Model and Revenue at Risk",
        "",
        "### 1. K-Means Sweep (`K = 2..8`)",
        "",
        "| K | Inertia | Silhouette Score |",
        "|---:|---:|---:|",
    ]
    for r in sweep_rows:
        lines.append(f"| {r['k']} | {r['inertia']:.1f} | {r['silhouette']:.3f} |")

    lines.extend(
        [
            "",
            f"### 2. Segment Profiles (`K = {FINAL_K}`)",
            "",
            "Cluster numbers (`segment_id`) are arbitrary unordered labels assigned by K-means; only the profile means and business segment names carry meaning.",
            "",
            "| Segment ID | Segment Name | Size | Mean Tenure (mo) | Mean Hours/Wk | Mean Monthly Recharge (INR) | Churn Rate |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for p in sorted(profiles, key=lambda x: x["segment_id"]):
        lines.append(
            f"| {p['segment_id']} | {p['segment_name']} | {p['size']} | {p['mean_tenure_months']:.2f} | "
            f"{p['mean_hours_per_week']:.2f} | {p['mean_monthly_recharge_inr']:.2f} | {100.0 * p['churn_rate']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "#### Manual Assignment Verification (`tenure=4`, `hours=15`, `monthly_recharge=520`)",
            "",
            f"- Scaled vector: `[{', '.join(f'{v:.4f}' for v in hand_res['scaled_vector'])}]`",
            f"- Nearest centroid by hand: `{hand_res['nearest_segment_name']}` (cluster `{hand_res['nearest_segment_id']}`, distance `{hand_res['nearest_distance']:.4f}`; second nearest `{hand_res['second_nearest_distance']:.4f}`).",
            f"- `kmeans.predict` returned cluster `{hand_res['kmeans_predict_id']}` (agrees: `{hand_res['agrees_with_predict']}`).",
            "",
            "| Segment ID | Segment Name | Euclidean Distance |",
            "|---:|---|---:|",
        ]
    )
    for d in hand_res["distances"]:
        lines.append(f"| {d['segment_id']} | {d['segment_name']} | {d['distance']:.4f} |")

    lines.extend(
        [
            "",
            "### 3. Collinearity Among Viewing Features",
            "",
            "Correlation matrix:",
            "",
            "| Feature | " + " | ".join(f"`{c}`" for c in COLLINEAR_COLS) + " |",
            "|---|" + "|".join(["---:"] * len(COLLINEAR_COLS)) + "|",
        ]
    )
    mat = collinearity["matrix"]
    for rcol in COLLINEAR_COLS:
        vals = " | ".join(f"{mat[rcol][ccol]:.3f}" for ccol in COLLINEAR_COLS)
        lines.append(f"| `{rcol}` | {vals} |")

    lines.extend(
        [
            "",
            "Pairwise correlations:",
            "",
            "| Feature 1 | Feature 2 | Correlation `r` | `|r| > 0.9` |",
            "|---|---|---:|:---:|",
        ]
    )
    for p in sorted(collinearity["pairs"], key=lambda x: abs(x["corr"]), reverse=True):
        flag = "Yes" if p["abs_gt_0_9"] else "No"
        lines.append(f"| `{p['col1']}` | `{p['col2']}` | {p['corr']:.3f} | {flag} |")

    lines.extend(
        [
            "",
            f"### 4. Next-Cycle Spend Models (`churned == 0`, Train: {spend_res['n_train']}, Test: {spend_res['n_test']})",
            "",
            "| Model | Best Alpha | CV R2 (5-fold) | Test R2 | Test MAE (INR) | Test RMSE (INR) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in ("LinearRegression", "Ridge", "Lasso"):
        m = spend_res["models"][name]
        alpha_str = "-" if m["best_alpha"] is None else f"{m['best_alpha']}"
        lines.append(
            f"| {name} | {alpha_str} | {m['cv_r2']:.4f} | {m['test_r2']:.4f} | {m['test_mae']:.2f} | {m['test_rmse']:.2f} |"
        )

    lines.extend(
        [
            "",
            "#### Lasso Coefficients (`alpha = " + str(spend_res["models"]["Lasso"]["best_alpha"]) + "`)",
            "",
            "| Feature | Standardised Coefficient | Zeroed? |",
            "|---|---:|:---:|",
        ]
    )
    for feat, coef in spend_res["lasso_coefs"].items():
        z = "Yes" if coef == 0.0 else "No"
        lines.append(f"| `{feat}` | {coef:+.4f} | {z} |")

    lines.extend(
        [
            "",
            "#### Subsample Stability (`hours_watched_per_week` Coefficient Across 5x 80% Subsamples)",
            "",
            "| Model | Std (`ddof=0`, Population) | Std (`ddof=1`, Sample) |",
            "|---|---:|---:|",
            f"| `LinearRegression` | {stability['lr_std_ddof0']:.4f} | {stability['lr_std_ddof1']:.4f} |",
            f"| `Ridge(alpha=30)` | {stability['ridge_std_ddof0']:.4f} | {stability['ridge_std_ddof1']:.4f} |",
            "",
            "### 5. Top-15 Revenue at Risk (`outputs/retention_priority.csv`)",
            "",
            "This priority list is built from test-set subscribers whose churn outcome is already known, so it illustrates the ranking method and is not a forward-looking evaluation.",
            "",
            f"- **Top-15 total revenue at risk:** INR {priority_res['sum_revenue_at_risk']:,.2f}",
            f"- **Actual churners among top 15:** {priority_res['n_churned']} / 15",
            "",
            "| Subscriber ID | Churn Prob | Pred Next Recharge (INR) | Revenue at Risk (INR) | Segment | Churned |",
            "|---|---:|---:|---:|---|---:|",
        ]
    )
    for _, r in priority_res["top15"].iterrows():
        lines.append(
            f"| {r['subscriber_id']} | {r['churn_probability']:.4f} | {r['predicted_next_recharge_inr']:.2f} | "
            f"{r['revenue_at_risk_inr']:.2f} | {r['segment_name']} | {int(r['churned'])} |"
        )
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def print_summary_and_invariants(
    sweep_rows: list[dict],
    profiles: list[dict],
    hand_res: dict,
    collinearity: dict,
    spend_res: dict,
    stability: dict,
    priority_res: dict,
    seg_df: pd.DataFrame,
) -> None:
    """Print full Part C results and structural invariant CHECK table."""
    print("=== K-Means Sweep (K=2..8) ===")
    for r in sweep_rows:
        print(f"  K={r['k']}: inertia={r['inertia']:.1f}, silhouette={r['silhouette']:.3f}")

    print(f"\n=== K={FINAL_K} Segment Profiles ===")
    for p in sorted(profiles, key=lambda x: x["segment_id"]):
        print(
            f"  id={p['segment_id']} ({p['segment_name']:<17}) | size={p['size']:>3} | "
            f"tenure={p['mean_tenure_months']:>5.2f} | hours={p['mean_hours_per_week']:>5.2f} | "
            f"recharge={p['mean_monthly_recharge_inr']:>6.2f} | churn={100*p['churn_rate']:>5.2f}%"
        )

    print("\n=== Hand Assignment (4, 15, 520) ===")
    for d in hand_res["distances"]:
        print(f"  id={d['segment_id']} ({d['segment_name']:<17}): dist={d['distance']:.4f}")
    print(f"  Agrees with kmeans.predict: {hand_res['agrees_with_predict']}")

    print("\n=== Viewing Feature Correlations ===")
    for p in sorted(collinearity["pairs"], key=lambda x: abs(x["corr"]), reverse=True):
        print(f"  {p['col1']} vs {p['col2']}: {p['corr']:.3f} (|r|>0.9: {p['abs_gt_0_9']})")

    print(f"\n=== Spend Regression (train={spend_res['n_train']}, test={spend_res['n_test']}) ===")
    for name in ("LinearRegression", "Ridge", "Lasso"):
        m = spend_res["models"][name]
        print(
            f"  {name:<16} | alpha={str(m['best_alpha']):<5} | cv_r2={m['cv_r2']:.4f} | "
            f"test_r2={m['test_r2']:.4f} | MAE={m['test_mae']:.2f} | RMSE={m['test_rmse']:.2f}"
        )
    print(f"  Lasso zeroed coefficients: {spend_res['lasso_zero_features']}")

    print("\n=== Stability Experiment (hours_watched_per_week coef std) ===")
    print(f"  LinearRegression: ddof=0 -> {stability['lr_std_ddof0']:.4f}, ddof=1 -> {stability['lr_std_ddof1']:.4f}")
    print(f"  Ridge(alpha=30):  ddof=0 -> {stability['ridge_std_ddof0']:.4f}, ddof=1 -> {stability['ridge_std_ddof1']:.4f}")

    print("\n=== Top-15 Revenue at Risk ===")
    print(priority_res["top15"].to_string(index=False))
    print(
        f"Top-15 Sum Revenue at Risk: INR {priority_res['sum_revenue_at_risk']:,.2f} | "
        f"Actual churners: {priority_res['n_churned']}/15"
    )

    checks = [
        ("segments_rows", len(seg_df), "2400 rows", "PASS" if len(seg_df) == 2400 else "FAIL"),
        ("hand_agrees_predict", hand_res["agrees_with_predict"], "True", "PASS" if hand_res["agrees_with_predict"] else "FAIL"),
        ("distinct_segment_names", len({p["segment_name"] for p in profiles}), "4 distinct names", "PASS" if len({p["segment_name"] for p in profiles}) == 4 else "FAIL"),
        ("ridge_std_lt_lr_std", f"{stability['ridge_std_ddof0']:.4f} < {stability['lr_std_ddof0']:.4f}", "Ridge < LR", "PASS" if stability["ridge_std_ddof0"] < stability["lr_std_ddof0"] else "FAIL"),
        ("priority_rows", len(priority_res["top15"]), "15 rows", "PASS" if len(priority_res["top15"]) == 15 else "FAIL"),
        ("priority_churners_ge_9", priority_res["n_churned"], ">= 9", "PASS" if priority_res["n_churned"] >= 9 else "FAIL"),
    ]
    print("\nCHECK TABLE (src/c_segments.py)")
    print(f"{'Metric':<26} | {'My Value':<24} | {'Invariant':<18} | {'Status'}")
    print("-" * 78)
    for m, v, inv, st in checks:
        print(f"{m:<26} | {str(v):<24} | {inv:<18} | {st}")


def main() -> None:
    """Run full Part C pipeline and write segments, retention priority, metrics JSON, and readme_c.md."""
    subs, test_scores = load_inputs()
    sweep_rows, scaler, X_scaled = sweep_kmeans(subs)
    km, labels, profiles, name_map = profile_and_name_clusters(subs, X_scaled, k=FINAL_K, seed=SEED)
    hand_res = assign_new_subscriber_by_hand(scaler, km, name_map)
    seg_df = save_segments_csv(subs, labels, name_map)

    collinearity = compute_collinearity(subs)
    spend_res = fit_spend_models(subs, seed=SEED)
    stability = run_stability_experiment(spend_res["X_train"], spend_res["y_train"])
    priority_res = build_retention_priority(subs, test_scores, seg_df, spend_res["ridge_best_estimator"])

    save_metrics_json(sweep_rows, profiles, hand_res, collinearity, spend_res, stability, priority_res)
    write_readme_c(sweep_rows, profiles, hand_res, collinearity, spend_res, stability, priority_res)
    print_summary_and_invariants(sweep_rows, profiles, hand_res, collinearity, spend_res, stability, priority_res, seg_df)


if __name__ == "__main__":
    main()
