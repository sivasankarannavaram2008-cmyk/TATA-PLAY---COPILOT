"""Verification script for Part C: assert every reference value and tolerance in BRIEF.md."""
from __future__ import annotations

import json
import os
import sys
import numpy as np
import pandas as pd


METRICS_PATH = os.path.join("outputs", "part_c_metrics.json")
SEGMENTS_PATH = os.path.join("outputs", "segments.csv")
PRIORITY_PATH = os.path.join("outputs", "retention_priority.csv")


def verify_all() -> int:
    """Assert Part C metrics JSON, segments.csv, and retention_priority.csv against BRIEF.md references."""
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)

    seg_df = pd.read_csv(SEGMENTS_PATH)
    pri_df = pd.read_csv(PRIORITY_PATH)

    checks = []

    def add(name: str, actual, ref, ok: bool) -> None:
        """Record a comparison row."""
        checks.append((name, actual, ref, "PASS" if ok else "FAIL"))

    ref_sweep = {
        2: (3728.2, 0.420),
        3: (2813.0, 0.346),
        4: (2193.9, 0.340),
        5: (1781.1, 0.343),
        6: (1502.5, 0.344),
        7: (1292.8, 0.364),
        8: (1191.4, 0.336),
    }
    for row in m["kmeans_sweep"]:
        k = row["k"]
        ri, rs = ref_sweep[k]
        add(f"k{k}_inertia", round(row["inertia"], 1), f"{ri} (+/-5%)", abs(row["inertia"] - ri) <= 0.05 * ri)
        add(f"k{k}_silhouette", round(row["silhouette"], 3), f"{rs:.3f} (+/-0.03)", abs(row["silhouette"] - rs) <= 0.03)

    profiles = m["profiles"]
    sizes_sorted = sorted(p["size"] for p in profiles)
    ref_sizes = sorted([593, 543, 480, 784])
    add("k4_sizes_sorted", sizes_sorted, ref_sizes, all(abs(a - b) <= 0.05 * b for a, b in zip(sizes_sorted, ref_sizes)))

    at_risk = next(p for p in profiles if p["segment_name"] == "At-Risk")
    premium = next(p for p in profiles if p["segment_name"] == "Premium")
    add("at_risk_profile", (at_risk["size"], round(at_risk["mean_tenure_months"], 2), round(at_risk["churn_rate"], 3)), "(~784, ~6.3, ~0.33)", abs(at_risk["size"] - 784) <= 40 and abs(at_risk["mean_tenure_months"] - 6.3) <= 0.5 and abs(at_risk["churn_rate"] - 0.33) <= 0.03)
    add("premium_profile", (premium["size"], round(premium["mean_monthly_recharge_inr"], 1), round(premium["churn_rate"], 3)), "(~480, ~942, ~0.11)", abs(premium["size"] - 480) <= 25 and abs(premium["mean_monthly_recharge_inr"] - 942) <= 30 and abs(premium["churn_rate"] - 0.11) <= 0.03)

    hand = m["hand_assignment"]
    add("hand_nearest_segment", hand["nearest_segment_name"], "At-Risk", hand["nearest_segment_name"] == "At-Risk")
    add("hand_nearest_dist", round(hand["nearest_distance"], 3), "~0.15 (+/-0.05)", abs(hand["nearest_distance"] - 0.15) <= 0.05)
    add("hand_second_dist", round(hand["second_nearest_distance"], 3), "~1.70 (+/-0.20)", abs(hand["second_nearest_distance"] - 1.70) <= 0.20)
    add("hand_agrees_predict", hand["agrees_with_predict"], True, hand["agrees_with_predict"] is True)

    add("segments_schema_rows", (len(seg_df), list(seg_df.columns)), (2400, ["subscriber_id", "segment_id", "segment_name"]), len(seg_df) == 2400 and list(seg_df.columns) == ["subscriber_id", "segment_id", "segment_name"])

    high_pairs = {
        tuple(sorted((p["col1"], p["col2"]))): round(p["corr"], 3)
        for p in m["collinearity"]["high_pairs"]
    }
    ref_pairs = {
        ("hd_hours_per_week", "hours_watched_per_week"): 0.979,
        ("hours_watched_per_week", "sports_hours_per_week"): 0.947,
        ("channels_watched", "hours_watched_per_week"): 0.938,
        ("hd_hours_per_week", "sports_hours_per_week"): 0.927,
        ("channels_watched", "hd_hours_per_week"): 0.921,
    }
    pairs_ok = set(high_pairs) == set(ref_pairs) and all(abs(high_pairs[k] - ref_pairs[k]) <= 0.005 for k in ref_pairs)
    add("collinear_pairs_gt_0_9", len(high_pairs), "5 pairs (0.921..0.979)", pairs_ok)

    sp = m["spend"]
    add("spend_split_sizes", (sp["n_train"], sp["n_test"]), (1508, 378), (sp["n_train"], sp["n_test"]) == (1508, 378))
    add("ridge_best_alpha", sp["models"]["Ridge"]["best_alpha"], 0.01, sp["models"]["Ridge"]["best_alpha"] == 0.01)
    add("lasso_best_alpha", sp["models"]["Lasso"]["best_alpha"], 0.1, sp["models"]["Lasso"]["best_alpha"] == 0.1)

    for mname in ("LinearRegression", "Ridge", "Lasso"):
        mod = sp["models"][mname]
        ok = (
            abs(mod["test_r2"] - 0.993) <= 0.005
            and abs(mod["test_mae"] - 20.0) <= 3.0
            and abs(mod["test_rmse"] - 25.0) <= 3.0
        )
        add(
            f"{mname}_test_metrics",
            (round(mod["test_r2"], 4), round(mod["test_mae"], 2), round(mod["test_rmse"], 2)),
            "R2~0.993, MAE~20, RMSE~25",
            ok,
        )

    add(
        "lasso_zero_features",
        sorted(sp["lasso_zero_features"]),
        sorted(["tenure_months", "hours_watched_per_week", "channels_watched"]),
        set(sp["lasso_zero_features"]) == {"tenure_months", "hours_watched_per_week", "channels_watched"},
    )

    st = m["stability"]
    add(
        "stability_ddof0_lr_vs_ridge",
        (round(st["lr_std_ddof0"], 3), round(st["ridge_std_ddof0"], 3)),
        "~1.95 vs ~0.90 (Ridge < LR)",
        abs(st["lr_std_ddof0"] - 1.95) <= 0.30 and abs(st["ridge_std_ddof0"] - 0.90) <= 0.20 and st["ridge_std_ddof0"] < st["lr_std_ddof0"],
    )

    expected_cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    calc_diff = float(np.max(np.abs(pri_df["revenue_at_risk_inr"] - pri_df["churn_probability"] * pri_df["predicted_next_recharge_inr"])))
    is_desc = bool(pri_df["revenue_at_risk_inr"].is_monotonic_decreasing)
    add(
        "priority_schema_and_order",
        (len(pri_df), list(pri_df.columns) == expected_cols, is_desc, round(calc_diff, 8)),
        "(15, True, True, 0.0)",
        len(pri_df) == 15 and list(pri_df.columns) == expected_cols and is_desc and calc_diff < 1e-6,
    )
    n_churned_15 = int((pri_df["churned"] == 1).sum())
    add("priority_churners_bar", n_churned_15, ">= 9 (ref ~12)", n_churned_15 >= 9)

    print("CHECK TABLE (checks/check_c.py)")
    print(f"{'Check':<28} | {'My Value':<36} | {'Reference':<32} | {'Status'}")
    print("-" * 108)
    failures = 0
    for name, val, ref, status in checks:
        if status != "PASS":
            failures += 1
        vs, rs = str(val), str(ref)
        if len(vs) > 36:
            vs = vs[:33] + "..."
        if len(rs) > 32:
            rs = rs[:29] + "..."
        print(f"{name:<28} | {vs:<36} | {rs:<32} | {status}")

    print(f"\nSummary: {len(checks) - failures}/{len(checks)} checks PASSED.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(verify_all())
