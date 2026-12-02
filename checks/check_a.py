"""Verification script for Part A: assert every exact reference value in BRIEF.md."""
from __future__ import annotations

import os
import sys
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.a_clean import audit_raw_data
from src.a_sql import run_queries


CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")


def verify_all() -> int:
    """Compare all Part A raw audit, cleaned table, and SQL query values against exact brief references."""
    _, _, audit = audit_raw_data()
    sa = audit["subscribers"]
    ra = audit["recharges"]

    subs_clean = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech_clean = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))
    plans_raw = pd.read_csv(os.path.join("data", "raw", "plans.csv"))
    plans_clean = pd.read_csv(os.path.join(CLEAN_DIR, "plans.csv"))
    sql_res = run_queries(DB_PATH, SQL_PATH)

    checks = []

    def add(name: str, actual, ref) -> None:
        """Record a comparison row between actual and reference values."""
        checks.append((name, actual, ref, "PASS" if actual == ref else "FAIL"))

    # Raw subscribers audit
    add("raw_subs_rows", sa["rows"], 2415)
    add("raw_subs_exact_duplicates", sa["exact_duplicates"], 15)
    add("raw_subs_distinct_ids", sa["distinct_subscriber_id"], 2400)
    add("raw_subs_blank_age", sa["blank_age"], 99)
    add("raw_subs_age_outside_10_100", sa["age_outside_10_100"], 6)
    add("raw_subs_blank_payment_mode", sa["blank_payment_mode"], 116)
    add("raw_subs_city_spellings", sa["distinct_city_spellings"], 22)
    add("raw_subs_auto_renew_spellings", sa["distinct_auto_renew_spellings"], 6)
    add("raw_subs_blank_next_cycle", sa["blank_next_cycle_recharge_inr"], 516)

    # Raw recharges audit
    add("raw_rech_rows", ra["rows"], 13055)
    add("raw_rech_exact_duplicates", ra["exact_duplicates"], 60)
    add("raw_rech_distinct_ids", ra["distinct_recharge_id"], 12995)
    add("raw_rech_non_numeric_amounts", ra["non_numeric_amount_inr"], 366)
    add("raw_rech_status_spellings", ra["distinct_status_spellings"], 6)
    add("raw_rech_orphan_rows", ra["orphan_subscriber_rows"], 10)

    # Clean subscribers
    add("clean_subs_rows", len(subs_clean), 2400)
    add(
        "clean_subs_city_counts",
        subs_clean["city"].value_counts().to_dict(),
        {
            "Mumbai": 524,
            "Delhi": 436,
            "Chennai": 391,
            "Bengaluru": 386,
            "Hyderabad": 262,
            "Pune": 245,
            "Kolkata": 156,
        },
    )
    add("clean_subs_auto_renew_counts", subs_clean["auto_renew"].value_counts().to_dict(), {"No": 1355, "Yes": 1045})
    add("clean_subs_missing_age", int(subs_clean["age"].isna().sum()), 104)
    add("clean_subs_missing_payment_mode", int(subs_clean["payment_mode"].isna().sum()), 114)
    add("clean_subs_churned_count", int((subs_clean["churned"] == 1).sum()), 514)
    add("clean_subs_churned_pct", round(100.0 * (subs_clean["churned"] == 1).mean(), 2), 21.42)

    # Clean recharges & plans
    add("clean_rech_rows", len(rech_clean), 12985)
    rech_dedup_non_orphan = pd.read_csv(os.path.join("data", "raw", "recharges.csv")).drop_duplicates()
    rech_dedup_non_orphan = rech_dedup_non_orphan[
        rech_dedup_non_orphan["subscriber_id"].isin(set(subs_clean["subscriber_id"]))
    ]
    rebuilt_count = int(pd.to_numeric(rech_dedup_non_orphan["amount_inr"], errors="coerce").isna().sum())
    add("clean_rech_amounts_rebuilt", rebuilt_count, 364)
    add(
        "clean_rech_status_counts",
        rech_clean["status"].value_counts().to_dict(),
        {"success": 11442, "failed": 1422, "pending": 121},
    )
    add(
        "clean_rech_total_success_inr",
        int(rech_clean.loc[rech_clean["status"] == "success", "amount_inr"].sum()),
        6457573,
    )
    add("clean_plans_unchanged", plans_clean.equals(plans_raw), True)
    add("db_exists", os.path.exists(DB_PATH), True)

    # Q1: all 6 rows
    q1_actual = [
        (
            r["plan_name"],
            int(r["total_revenue_inr"]),
            round(float(r["avg_recharge_inr"]), 2),
            int(r["subscriber_count"]),
        )
        for _, r in sql_res["Q1"].iterrows()
    ]
    q1_ref = [
        ("Premium", 1471199, 860.35, 339),
        ("Standard", 1323622, 492.60, 559),
        ("Standard HD", 1283471, 645.61, 407),
        ("Premium Plus", 1262398, 1075.30, 228),
        ("Basic", 782554, 326.61, 493),
        ("Basic Lite", 334329, 224.83, 298),
    ]
    add("q1_all_6_rows", q1_actual, q1_ref)

    # Q2: 76 total, 68 tenure_months = 0
    q2 = sql_res["Q2"]
    add("q2_never_recharged_total", len(q2), 76)
    add("q2_never_recharged_tenure_0", int((q2["tenure_months"] == 0).sum()), 68)

    # Q3: rank-1 counts per city & Kolkata top 4 rows
    q3 = sql_res["Q3"]
    rank1_counts = q3.loc[q3["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    add(
        "q3_rank1_counts_per_city",
        rank1_counts,
        {
            "Bengaluru": 10,
            "Chennai": 10,
            "Delhi": 5,
            "Hyderabad": 5,
            "Kolkata": 2,
            "Mumbai": 6,
            "Pune": 4,
        },
    )
    row1_counts = q3.loc[q3["row_num"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    add(
        "q3_rownum1_counts_per_city",
        row1_counts,
        {c: 1 for c in ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai", "Pune"]},
    )
    kol_actual = [
        (
            r["subscriber_id"],
            int(r["total_amount_inr"]),
            int(r["rnk"]),
            int(r["dense_rnk"]),
            int(r["row_num"]),
        )
        for _, r in q3.loc[q3["city"] == "Kolkata"].head(4).iterrows()
    ]
    kol_ref = [
        ("TP00074", 6876, 1, 1, 1),
        ("TP00917", 6876, 1, 1, 2),
        ("TP00143", 6582, 3, 2, 3),
        ("TP01355", 6582, 3, 2, 4),
    ]
    add("q3_kolkata_first_4_rows", kol_actual, kol_ref)

    # Q4: TP00010 5 rows ending at 2,490
    q4 = sql_res["Q4"]
    add("q4_tp00010_row_count", len(q4), 5)
    add("q4_tp00010_final_running_total", int(q4["running_total_inr"].iloc[-1]), 2490)

    print("CHECK TABLE (checks/check_a.py)")
    print(f"{'Check':<34} | {'My Value':<42} | {'Reference':<42} | {'Status'}")
    print("-" * 132)
    failures = 0
    for name, actual, ref, status in checks:
        if status != "PASS":
            failures += 1
        a_str = str(actual)
        r_str = str(ref)
        if len(a_str) > 42:
            a_str = a_str[:39] + "..."
        if len(r_str) > 42:
            r_str = r_str[:39] + "..."
        print(f"{name:<34} | {a_str:<42} | {r_str:<42} | {status}")

    print(f"\nSummary: {len(checks) - failures}/{len(checks)} checks PASSED.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(verify_all())
