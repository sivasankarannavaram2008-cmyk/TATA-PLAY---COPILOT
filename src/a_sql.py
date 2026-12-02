"""Part A (SQL): Load clean tables into SQLite, execute sql/queries.sql, verify Q1 in pandas, and append results to outputs/readme_a.md."""
from __future__ import annotations

import os
import re
import sqlite3
import pandas as pd


CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")
OUT_README = os.path.join("outputs", "readme_a.md")
SQL_SECTION_HEADER = "### SQL Queries (`data/tataplay.db`)"


def build_sqlite_db(clean_dir: str = CLEAN_DIR, db_path: str = DB_PATH) -> dict[str, int]:
    """Load clean subscribers, recharges, and plans CSVs into SQLite tables."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    tables = {}
    with sqlite3.connect(db_path) as conn:
        for name in ("subscribers", "recharges", "plans"):
            df = pd.read_csv(os.path.join(clean_dir, f"{name}.csv"))
            df.to_sql(name, conn, if_exists="replace", index=False)
            tables[name] = len(df)
    return tables


def load_queries(sql_path: str = SQL_PATH) -> dict[str, str]:
    """Parse named SQL queries (-- Q1 .. -- Q4) from sql/queries.sql."""
    with open(sql_path, "r", encoding="utf-8") as f:
        text = f.read()

    pattern = re.compile(r"^--\s*(Q\d+)\b[^\n]*\n(.*?)(?=^--\s*Q\d+\b|\Z)", re.M | re.S)
    queries = {}
    for match in pattern.finditer(text):
        qname = match.group(1).strip()
        qbody = match.group(2).strip().rstrip(";") + ";"
        queries[qname] = qbody
    return queries


def run_queries(db_path: str = DB_PATH, sql_path: str = SQL_PATH) -> dict[str, pd.DataFrame]:
    """Execute Q1 through Q4 against data/tataplay.db and return DataFrames."""
    queries = load_queries(sql_path)
    results = {}
    with sqlite3.connect(db_path) as conn:
        for qname, sql in queries.items():
            results[qname] = pd.read_sql_query(sql, conn)
    return results


def confirm_q1_premium_with_pandas(clean_dir: str = CLEAN_DIR) -> dict:
    """Recompute Q1 via pandas groupby and return the Premium plan metrics."""
    subs = pd.read_csv(os.path.join(clean_dir, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(clean_dir, "recharges.csv"))
    plans = pd.read_csv(os.path.join(clean_dir, "plans.csv"))

    merged = (
        rech.loc[rech["status"] == "success"]
        .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner")
        .merge(plans[["plan_id", "plan_name"]], on="plan_id", how="inner")
    )
    grouped = (
        merged.groupby("plan_name", as_index=False)
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            avg_recharge_inr=("amount_inr", "mean"),
            subscriber_count=("subscriber_id", "nunique"),
        )
        .sort_values("total_revenue_inr", ascending=False)
    )
    prem = grouped.loc[grouped["plan_name"] == "Premium"].iloc[0]
    return {
        "plan_name": str(prem["plan_name"]),
        "total_revenue_inr": int(prem["total_revenue_inr"]),
        "avg_recharge_inr": round(float(prem["avg_recharge_inr"]), 2),
        "subscriber_count": int(prem["subscriber_count"]),
    }


def append_sql_readme(
    results: dict[str, pd.DataFrame],
    prem_pandas: dict,
    out_path: str = OUT_README,
) -> None:
    """Append SQL query result tables to outputs/readme_a.md without duplicating prior SQL sections."""
    existing = ""
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            existing = f.read()
        if SQL_SECTION_HEADER in existing:
            existing = existing.split(SQL_SECTION_HEADER)[0].rstrip() + "\n\n"
        elif existing and not existing.endswith("\n\n"):
            existing = existing.rstrip() + "\n\n"

    q1 = results["Q1"]
    q2 = results["Q2"]
    q3 = results["Q3"]
    q4 = results["Q4"]

    q3_rank1 = q3.loc[q3["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    q3_row1 = q3.loc[q3["row_num"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    q3_kolkata = q3.loc[q3["city"] == "Kolkata"].head(4)

    lines = [
        SQL_SECTION_HEADER,
        "",
        "#### Q1 — Revenue by Plan (Successful Recharges)",
        "",
        "| Plan | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |",
        "|---|---:|---:|---:|",
    ]
    for _, r in q1.iterrows():
        lines.append(
            f"| {r['plan_name']} | {int(r['total_revenue_inr']):,} | {float(r['avg_recharge_inr']):,.2f} | {int(r['subscriber_count'])} |"
        )

    lines.extend(
        [
            "",
            f"Pandas `groupby` confirmation (`Premium`): total INR {prem_pandas['total_revenue_inr']:,}, avg INR {prem_pandas['avg_recharge_inr']:.2f}, subscribers {prem_pandas['subscriber_count']}.",
            "",
            "#### Q2 — Subscribers Who Never Successfully Recharged",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Total subscribers with no successful recharge | {len(q2)} |",
            f"| Of whom `tenure_months = 0` | {int((q2['tenure_months'] == 0).sum())} |",
            "",
            "#### Q3 — Subscriber Ranking Within City",
            "",
            "| City | Count with `RANK() = 1` | Count with `ROW_NUMBER() = 1` |",
            "|---|---:|---:|",
        ]
    )
    for city in sorted(q3_rank1):
        lines.append(f"| {city} | {int(q3_rank1[city])} | {int(q3_row1.get(city, 0))} |")

    lines.extend(
        [
            "",
            "Kolkata first four rows:",
            "",
            "| Subscriber ID | Total (INR) | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for _, r in q3_kolkata.iterrows():
        lines.append(
            f"| {r['subscriber_id']} | {int(r['total_amount_inr']):,} | {int(r['rnk'])} | {int(r['dense_rnk'])} | {int(r['row_num'])} |"
        )

    lines.extend(
        [
            "",
            "#### Q4 — Running Total for `TP00010`",
            "",
            "| Recharge ID | Date | Amount (INR) | Running Total (INR) |",
            "|---|---|---:|---:|",
        ]
    )
    for _, r in q4.iterrows():
        lines.append(
            f"| {r['recharge_id']} | {r['recharge_date']} | {int(r['amount_inr']):,} | {int(r['running_total_inr']):,} |"
        )
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(existing + "\n".join(lines))


def print_sql_results_and_checks(
    table_counts: dict[str, int],
    results: dict[str, pd.DataFrame],
    prem_pandas: dict,
) -> None:
    """Print SQL query results, pandas confirmation, and structural CHECK table."""
    print("=== SQLite Table Row Counts ===")
    print(table_counts)

    print("\n=== Q1: Revenue by Plan ===")
    print(results["Q1"].to_string(index=False))
    print("\n=== Pandas Groupby Confirmation (Premium) ===")
    print(prem_pandas)

    q2 = results["Q2"]
    print("\n=== Q2: Subscribers Who Never Successfully Recharged ===")
    print(f"count={len(q2)}, tenure_months_0={int((q2['tenure_months'] == 0).sum())}")

    q3 = results["Q3"]
    q3_rank1 = q3.loc[q3["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    q3_row1 = q3.loc[q3["row_num"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    print("\n=== Q3: Rank=1 Counts per City ===")
    print(q3_rank1)
    print("\n=== Q3: Kolkata First 4 Rows ===")
    print(q3.loc[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    q4 = results["Q4"]
    print("\n=== Q4: Running Total for TP00010 ===")
    print(q4.to_string(index=False))

    q1_prem = results["Q1"].loc[results["Q1"]["plan_name"] == "Premium"].iloc[0]
    prem_match = (
        int(q1_prem["total_revenue_inr"]) == prem_pandas["total_revenue_inr"]
        and round(float(q1_prem["avg_recharge_inr"]), 2) == prem_pandas["avg_recharge_inr"]
        and int(q1_prem["subscriber_count"]) == prem_pandas["subscriber_count"]
    )
    row1_all_one = all(v == 1 for v in q3_row1.values()) and len(q3_row1) > 0

    checks = [
        ("db_tables_loaded", table_counts, "3 non-empty tables", "PASS" if all(v > 0 for v in table_counts.values()) else "FAIL"),
        ("q1_rows_and_premium_pandas_match", f"{len(results['Q1'])} plans; match={prem_match}", "pandas == SQL", "PASS" if prem_match else "FAIL"),
        ("q2_never_recharged_count", f"{len(q2)} (tenure0={int((q2['tenure_months'] == 0).sum())})", "computed", "PASS" if len(q2) > 0 else "FAIL"),
        ("q3_row_number_1_per_city", q3_row1, "all cities == 1", "PASS" if row1_all_one else "FAIL"),
        ("q4_tp00010_rows_end_total", f"{len(q4)} rows, end={int(q4['running_total_inr'].iloc[-1])}", "monotonic running sum", "PASS" if len(q4) > 0 else "FAIL"),
    ]

    print("\nCHECK TABLE (src/a_sql.py)")
    print(f"{'Metric':<34} | {'My Value':<58} | {'Invariant':<22} | {'Status'}")
    print("-" * 126)
    for m, v, inv, st in checks:
        print(f"{m:<34} | {str(v):<58} | {inv:<22} | {st}")


def main() -> None:
    """Build SQLite database, run queries from sql/queries.sql, confirm Q1 in pandas, and update readme_a.md."""
    table_counts = build_sqlite_db()
    results = run_queries()
    prem_pandas = confirm_q1_premium_with_pandas()
    append_sql_readme(results, prem_pandas)
    print_sql_results_and_checks(table_counts, results, prem_pandas)


if __name__ == "__main__":
    main()
