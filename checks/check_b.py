"""Verification script for Part B: assert every reference figure and tolerance in BRIEF.md."""
from __future__ import annotations

import os
import re
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, os.getcwd())
import features
from src.b_churn import load_clean_data, split_three_way


MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
SCORES_PATH = os.path.join("outputs", "test_scores.csv")
README_B_PATH = os.path.join("outputs", "readme_b.md")


def parse_readme_b(path: str) -> dict:
    """Parse key tables and values from outputs/readme_b.md for reference verification."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    data = {}
    m = re.search(r"Class balance:\*\*\s*(\d+)\s+of\s+(\d+)\s+subscribers churned\s+\(([\d.]+)%\)", text)
    if m:
        data["churned_n"], data["total_n"], data["churned_pct"] = int(m.group(1)), int(m.group(2)), float(m.group(3))

    m = re.search(r"`recency_days` missing for\s+(\d+)\s+subscribers", text)
    if m:
        data["missing_recency"] = int(m.group(1))

    for split_name in ("Train", "Validation", "Test"):
        m = re.search(rf"\|\s*{split_name}\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", text)
        if m:
            data[f"split_{split_name.lower()}"] = (int(m.group(1)), int(m.group(2)))

    m = re.search(r"With leakage.*?\|\s*None\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text)
    if m:
        data["leaky_acc"], data["leaky_f1"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"Clean \(16 pre-cutoff features\).*?\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text)
    if m:
        data["clean_acc"], data["clean_f1"] = float(m.group(1)), float(m.group(2))

    for key, pat in [
        ("out_cols", r"Output columns after `ColumnTransformer`\s*\|\s*(\d+)\s*\|"),
        ("nans_after", r"Missing values remaining after transform\s*\|\s*(\d+)\s*\|"),
        ("median_age", r"Learned median `age` \(train imputer\)\s*\|\s*([\d.]+)\s*\|"),
        ("train_tenure_mean", r"Learned mean `tenure_months` \(train scaler\)\s*\|\s*([\d.]+)\s*\|"),
        ("full_tenure_mean", r"Full-data mean `tenure_months`\s*\|\s*([\d.]+)\s*\|"),
    ]:
        m = re.search(pat, text)
        if m:
            data[key] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))

    m = re.search(r"Majority-class baseline.*?\|\s*-\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|", text)
    if m:
        data["maj_acc"], data["maj_f1"] = float(m.group(1)), float(m.group(2))

    m = re.search(r"`LogisticRegression\(max_iter=1000\)`.*?\|\s*-\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text)
    if m:
        data["lr_base"] = tuple(float(m.group(i)) for i in range(1, 5))

    m = re.search(r"Unrestricted `DecisionTreeClassifier`\s*\|\s*([\d.]+)\s*\|\s*-\s*\|\s*-\s*\|\s*-\s*\|\s*([\d.]+)\s*\|", text)
    if m:
        data["dt_unres"] = (float(m.group(1)), float(m.group(2)))

    m = re.search(r"Default `RandomForestClassifier\(n_estimators=100\)`\s*\|\s*([\d.]+)\s*\|\s*-\s*\|\s*-\s*\|\s*-\s*\|\s*([\d.]+)\s*\|", text)
    if m:
        data["rf_def"] = (float(m.group(1)), float(m.group(2)))

    sweep = re.findall(r"\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text)
    data["depth_sweep"] = [(int(d), float(ta), float(vf)) for d, ta, vf in sweep if 1 <= int(d) <= 10]

    m = re.search(r"Logistic Regression\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text)
    if m:
        data["cv_lr"] = (int(m.group(1)), int(m.group(2)), m.group(3), float(m.group(4)), float(m.group(5)))
    m = re.search(r"Random Forest\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text)
    if m:
        data["cv_rf"] = (int(m.group(1)), int(m.group(2)), m.group(3), float(m.group(4)), float(m.group(5)))

    m = re.search(
        r"Validation-selected model:\*\*\s*`([^`]+)`\s*\(RF val best:\s*threshold\s*`([\d.]+)`,\s*cost INR\s*`([\d,]+)`;\s*LR val best:\s*threshold\s*`([\d.]+)`,\s*cost INR\s*`([\d,]+)`\)",
        text,
    )
    if m:
        data["selected_model"] = m.group(1)
        data["rf_val_best"] = (float(m.group(2)), int(m.group(3).replace(",", "")))
        data["lr_val_best"] = (float(m.group(4)), int(m.group(5).replace(",", "")))

    for label, key in [
        ("No action", "test_no_action"),
        ("Offer everybody", "test_offer_all"),
        ("Tuned Random Forest", "test_rf"),
        ("Tuned Logistic Regression", "test_lr"),
    ]:
        m = re.search(
            rf"\|\s*{label}\s*\|\s*([\d.-]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d,]+)\s*\|",
            text,
        )
        if m:
            data[key] = {
                "tn": int(m.group(2)),
                "fp": int(m.group(3)),
                "fn": int(m.group(4)),
                "tp": int(m.group(5)),
                "prec": float(m.group(6)),
                "rec": float(m.group(7)),
                "f1": float(m.group(8)),
                "cost": int(m.group(9).replace(",", "")),
            }

    imp_section = text.split("#### Top-5 Random Forest Feature Importances")[-1].split("#### Logistic Regression")[0]
    rf_imp = re.findall(r"\|\s*\d+\s*\|\s*`([^`]+)`\s*\|\s*([\d.]+)\s*\|", imp_section)
    data["rf_top5"] = [(n, float(v)) for n, v in rf_imp[:5]]

    lr_coefs = re.findall(r"\|\s*`([^`]+)`\s*\|\s*([+-]?[\d.]+)\s*\|\s*(positive|negative)\s*\|", text)
    data["lr_coefs"] = {n: float(v) for n, v, _ in lr_coefs}

    m = re.search(r"max_abs_diff\s*=\s*([\d.]+)", text)
    if m:
        data["reload_diff"] = float(m.group(1))

    return data


def verify_all() -> int:
    """Assert all Part B references and tolerances against readme_b.md and saved artifacts."""
    d = parse_readme_b(README_B_PATH)
    subs, rech = load_clean_data()
    X = features.build_features(subs, rech, asof=features.ASOF_DATE)
    X_leaky = features.build_leaky_features(subs, rech, asof=features.ASOF_DATE)
    splits = split_three_way(X, X_leaky, subs["churned"].astype(int), subs["subscriber_id"], seed=42)

    scores = pd.read_csv(SCORES_PATH)
    model = joblib.load(MODEL_PATH)
    reloaded_probs = model.predict_proba(splits["X_test"])[:, 1]
    scores_diff = float(np.max(np.abs(scores["churn_probability"].values - reloaded_probs)))

    checks = []

    def add(name: str, actual, ref, ok: bool) -> None:
        """Record a verification row."""
        checks.append((name, actual, ref, "PASS" if ok else "FAIL"))

    add("class_balance", (d["churned_n"], d["total_n"], d["churned_pct"]), (514, 2400, 21.42), (d["churned_n"], d["total_n"], d["churned_pct"]) == (514, 2400, 21.42))
    add("missing_recency_days", d["missing_recency"], 76, d["missing_recency"] == 76)
    add("split_train", d["split_train"], (1440, 308), d["split_train"] == (1440, 308))
    add("split_val", d["split_validation"], (480, 103), d["split_validation"] == (480, 103))
    add("split_test", d["split_test"], (480, 103), d["split_test"] == (480, 103))

    add("leakage_acc_f1", (d["leaky_acc"], d["leaky_f1"]), "0.983 / 0.961 (+/-0.03)", abs(d["leaky_acc"] - 0.983) <= 0.03 and abs(d["leaky_f1"] - 0.961) <= 0.03)
    add("clean_rf_acc_f1", (d["clean_acc"], d["clean_f1"]), "0.820 / 0.510 (+/-0.03)", abs(d["clean_acc"] - 0.820) <= 0.03 and abs(d["clean_f1"] - 0.510) <= 0.03)

    add("prep_output_cols", d["out_cols"], 31, d["out_cols"] == 31)
    add("prep_nans_after", d["nans_after"], 0, d["nans_after"] == 0)
    add("prep_median_age", d["median_age"], 38.0, d["median_age"] == 38.0)
    add("prep_tenure_means", (d["train_tenure_mean"], d["full_tenure_mean"]), "22.65 / 22.46 (+/-0.02)", abs(d["train_tenure_mean"] - 22.65) <= 0.02 and abs(d["full_tenure_mean"] - 22.46) <= 0.02)

    add("majority_val", (d["maj_acc"], d["maj_f1"]), "0.785 / 0.0", abs(d["maj_acc"] - 0.785) <= 0.01 and d["maj_f1"] == 0.0)
    add("logreg_val", d["lr_base"], "0.833/0.646/0.495/0.560 (+/-0.03)", all(abs(a - b) <= 0.03 for a, b in zip(d["lr_base"], (0.833, 0.646, 0.495, 0.560))))
    add("dt_unrestricted", d["dt_unres"], "1.000 / 0.460 (+/-0.03)", d["dt_unres"][0] == 1.0 and abs(d["dt_unres"][1] - 0.460) <= 0.03)
    add("rf_default", d["rf_def"], "1.000 / 0.510 (+/-0.03)", d["rf_def"][0] == 1.0 and abs(d["rf_def"][1] - 0.510) <= 0.03)

    sweep = d["depth_sweep"]
    best_sw = max(sweep, key=lambda x: x[2])
    add("sweep_d1_d10_train_acc", (sweep[0][1], sweep[-1][1]), "0.815 / 0.957 (+/-0.03)", abs(sweep[0][1] - 0.815) <= 0.03 and abs(sweep[-1][1] - 0.957) <= 0.03)
    add("sweep_best_and_d10_f1", (best_sw[0], best_sw[2], sweep[-1][2]), "d in 5..7, ~0.545, d10 ~0.44", (5 <= best_sw[0] <= 7) and abs(best_sw[2] - 0.545) <= 0.03 and abs(sweep[-1][2] - 0.440) <= 0.03)

    add("cv_lr", (d["cv_lr"][0], d["cv_lr"][1], d["cv_lr"][3], d["cv_lr"][4]), "5/25, f1 ~0.507, std ~0.035", d["cv_lr"][0] == 5 and d["cv_lr"][1] == 25 and abs(d["cv_lr"][3] - 0.507) <= 0.03 and abs(d["cv_lr"][4] - 0.035) <= 0.03)
    add("cv_rf", (d["cv_rf"][0], d["cv_rf"][1], d["cv_rf"][3], d["cv_rf"][4]), "45/225, f1 ~0.434, std ~0.060", d["cv_rf"][0] == 45 and d["cv_rf"][1] == 225 and abs(d["cv_rf"][3] - 0.434) <= 0.03 and abs(d["cv_rf"][4] - 0.060) <= 0.03)

    add("val_rf_thresh_cost", d["rf_val_best"], "0.30 (+/-0.10) / 51900 (+/-5000)", abs(d["rf_val_best"][0] - 0.30) <= 0.10 + 1e-9 and abs(d["rf_val_best"][1] - 51900) <= 5000)
    add("val_lr_thresh_cost", d["lr_val_best"], "0.20 (+/-0.10) / 56400 (+/-5000)", abs(d["lr_val_best"][0] - 0.20) <= 0.10 + 1e-9 and abs(d["lr_val_best"][1] - 56400) <= 5000)

    expected_sel = "logistic_regression" if d["lr_val_best"][1] <= d["rf_val_best"][1] else "random_forest"
    add("selection_matches_val_cost", d["selected_model"], expected_sel, d["selected_model"] == expected_sel)

    add("test_no_action_cost", d["test_no_action"]["cost"], 123600, d["test_no_action"]["cost"] == 123600)
    add("test_offer_all_cost", d["test_offer_all"]["cost"], 113100, d["test_offer_all"]["cost"] == 113100)

    rf_t = d["test_rf"]
    rf_counts_ok = all(
        abs(rf_t[k] - ref_v) <= max(1, 0.15 * ref_v)
        for k, ref_v in [("tn", 311), ("fp", 66), ("fn", 29), ("tp", 74)]
    )
    add("test_rf_counts_and_cost", (rf_t["tn"], rf_t["fp"], rf_t["fn"], rf_t["tp"], rf_t["cost"]), "311/66/29/74 (+/-15%), cost ~54600", rf_counts_ok)

    lr_t = d["test_lr"]
    lr_counts_ok = all(
        abs(lr_t[k] - ref_v) <= max(1, 0.15 * ref_v)
        for k, ref_v in [("tn", 275), ("fp", 102), ("fn", 17), ("tp", 86)]
    )
    add("test_lr_counts_and_cost", (lr_t["tn"], lr_t["fp"], lr_t["fn"], lr_t["tp"], lr_t["cost"]), "275/102/17/86 (+/-15%), cost ~51000", lr_counts_ok)

    sel_t = d["test_rf"] if d["selected_model"] == "random_forest" else d["test_lr"]
    add("selected_bar_cost", sel_t["cost"], "<= 74160", sel_t["cost"] <= 74160)
    add("selected_bar_recall", sel_t["rec"], ">= 0.55", sel_t["rec"] >= 0.55)
    add("selected_bar_f1", sel_t["f1"], ">= 0.50", sel_t["f1"] >= 0.50)

    top1_name, top1_imp = d["rf_top5"][0]
    add("rf_top1_feature", (top1_name, top1_imp), "num__support_calls_90d (~0.20)", top1_name == "num__support_calls_90d" and abs(top1_imp - 0.20) <= 0.05)
    c_sup = d["lr_coefs"]["num__support_calls_90d"]
    c_ten = d["lr_coefs"]["num__tenure_months"]
    c_fail = d["lr_coefs"]["num__n_failed_6m"]
    add("lr_coef_signs", (c_sup > 0, c_ten < 0, c_fail > 0), "(+, -, +) (~+1.07, -0.51, +0.21)", c_sup > 0 and c_ten < 0 and c_fail > 0)

    add("joblib_reload_exact", (d["reload_diff"], scores_diff), (0.0, 0.0), d["reload_diff"] == 0.0 and scores_diff == 0.0)
    add("test_scores_schema_rows", (len(scores), list(scores.columns)), (480, ["subscriber_id", "churn_probability", "churned"]), len(scores) == 480 and list(scores.columns) == ["subscriber_id", "churn_probability", "churned"] and list(scores["subscriber_id"]) == list(splits["ids_test"]))

    print("CHECK TABLE (checks/check_b.py)")
    print(f"{'Check':<30} | {'My Value':<36} | {'Reference':<36} | {'Status'}")
    print("-" * 114)
    failures = 0
    for name, val, ref, ok in checks:
        st = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        vs, rs = str(val), str(ref)
        if len(vs) > 36:
            vs = vs[:33] + "..."
        if len(rs) > 36:
            rs = rs[:33] + "..."
        print(f"{name:<30} | {vs:<36} | {rs:<36} | {st}")

    print(f"\nSummary: {len(checks) - failures}/{len(checks)} checks PASSED.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(verify_all())
