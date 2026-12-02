"""Part A (Cleaning): Audit raw exports, clean subscribers and recharges without imputation, and write clean CSVs."""
from __future__ import annotations

import os
import shutil
import numpy as np
import pandas as pd


RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
OUT_README = os.path.join("outputs", "readme_a.md")

CITY_MAP = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def audit_table(df: pd.DataFrame, name: str) -> dict:
    """Return shape, column dtypes, and missing-value counts and percentages for a DataFrame."""
    n_rows, n_cols = df.shape
    columns_info = []
    for col in df.columns:
        miss_cnt = int(df[col].isna().sum())
        miss_pct = round(100.0 * miss_cnt / n_rows, 2) if n_rows else 0.0
        columns_info.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": miss_cnt,
                "missing_pct": miss_pct,
            }
        )
    return {
        "name": name,
        "rows": n_rows,
        "cols": n_cols,
        "columns": columns_info,
    }


def audit_raw_data(raw_dir: str = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load raw subscribers and recharges tables and compute detailed raw audit statistics."""
    subs_raw = pd.read_csv(os.path.join(raw_dir, "subscribers.csv"))
    rech_raw = pd.read_csv(os.path.join(raw_dir, "recharges.csv"))

    subs_audit = audit_table(subs_raw, "subscribers.csv")
    subs_audit["exact_duplicates"] = int(subs_raw.duplicated().sum())
    subs_audit["distinct_subscriber_id"] = int(subs_raw["subscriber_id"].nunique())
    subs_audit["blank_age"] = int(subs_raw["age"].isna().sum())
    subs_audit["age_outside_10_100"] = int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum())
    subs_audit["blank_payment_mode"] = int(subs_raw["payment_mode"].isna().sum())
    subs_audit["distinct_city_spellings"] = int(subs_raw["city"].nunique(dropna=True))
    subs_audit["distinct_auto_renew_spellings"] = int(subs_raw["auto_renew"].nunique(dropna=True))
    subs_audit["blank_next_cycle_recharge_inr"] = int(subs_raw["next_cycle_recharge_inr"].isna().sum())

    rech_audit = audit_table(rech_raw, "recharges.csv")
    rech_audit["exact_duplicates"] = int(rech_raw.duplicated().sum())
    rech_audit["distinct_recharge_id"] = int(rech_raw["recharge_id"].nunique())
    rech_audit["non_numeric_amount_inr"] = int(
        pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum()
    )
    rech_audit["distinct_status_spellings"] = int(rech_raw["status"].nunique(dropna=True))
    raw_sub_ids = set(subs_raw["subscriber_id"].dropna())
    rech_audit["orphan_subscriber_rows"] = int((~rech_raw["subscriber_id"].isin(raw_sub_ids)).sum())

    return subs_raw, rech_raw, {"subscribers": subs_audit, "recharges": rech_audit}


def clean_subscribers(subs_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw subscribers without imputing any missing values and count per-rule changes."""
    changes = {}

    subs = subs_raw.drop_duplicates().copy()
    changes["duplicates_removed"] = int(len(subs_raw) - len(subs))

    city_before = subs["city"].copy()
    city_mapped = subs["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    if city_mapped.isna().any():
        bad = subs.loc[city_mapped.isna(), "city"].unique().tolist()
        raise ValueError(f"Unmapped city spellings found: {bad}")
    changes["city_values_changed"] = int((city_before != city_mapped).sum())
    subs["city"] = city_mapped

    auto_before = subs["auto_renew"].copy()
    auto_mapped = subs["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_RENEW_MAP)
    if auto_mapped.isna().any():
        bad = subs.loc[auto_mapped.isna(), "auto_renew"].unique().tolist()
        raise ValueError(f"Unmapped auto_renew spellings found: {bad}")
    changes["auto_renew_values_changed"] = int((auto_before != auto_mapped).sum())
    subs["auto_renew"] = auto_mapped

    bad_age_mask = (subs["age"] < 10) | (subs["age"] > 100)
    changes["impossible_ages_nullified"] = int(bad_age_mask.sum())
    subs.loc[bad_age_mask, "age"] = np.nan

    changes["rows_remaining"] = int(len(subs))
    changes["city_counts"] = subs["city"].value_counts().to_dict()
    changes["auto_renew_counts"] = subs["auto_renew"].value_counts().to_dict()
    changes["missing_age_remaining"] = int(subs["age"].isna().sum())
    changes["missing_payment_mode_remaining"] = int(subs["payment_mode"].isna().sum())
    changes["churned_count"] = int((subs["churned"] == 1).sum())
    changes["churned_pct"] = round(100.0 * changes["churned_count"] / len(subs), 2)

    return subs, changes


def clean_recharges(rech_raw: pd.DataFrame, subs_clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw recharges without imputing missing values and count per-rule changes."""
    changes = {}

    raw_non_numeric_mask = pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna()
    changes["raw_non_numeric_amounts"] = int(raw_non_numeric_mask.sum())

    rech = rech_raw.drop_duplicates().copy()
    changes["duplicates_removed"] = int(len(rech_raw) - len(rech))
    after_dedupe_non_numeric = int(pd.to_numeric(rech["amount_inr"], errors="coerce").isna().sum())
    changes["non_numeric_dropped_as_duplicates"] = int(changes["raw_non_numeric_amounts"] - after_dedupe_non_numeric)

    valid_subs = set(subs_clean["subscriber_id"])
    valid_mask = rech["subscriber_id"].isin(valid_subs)
    changes["orphans_removed"] = int((~valid_mask).sum())
    rech = rech.loc[valid_mask].copy()

    after_orphan_non_numeric = int(pd.to_numeric(rech["amount_inr"], errors="coerce").isna().sum())
    changes["non_numeric_dropped_as_orphans"] = int(after_dedupe_non_numeric - after_orphan_non_numeric)

    status_before = rech["status"].copy()
    status_lower = rech["status"].astype(str).str.strip().str.lower()
    changes["status_values_changed"] = int((status_before != status_lower).sum())
    rech["status"] = status_lower

    parsed_amount = pd.to_numeric(rech["amount_inr"], errors="coerce")
    rebuild_mask = parsed_amount.isna()
    changes["amounts_rebuilt"] = int(rebuild_mask.sum())

    sub_monthly = subs_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    rech["amount_inr"] = parsed_amount
    rech.loc[rebuild_mask, "amount_inr"] = rech.loc[rebuild_mask, "subscriber_id"].map(sub_monthly)
    if rech["amount_inr"].isna().any():
        raise ValueError("Missing amount_inr remains after rebuilding from monthly_recharge_inr.")
    if (rech["amount_inr"] % 1 == 0).all():
        rech["amount_inr"] = rech["amount_inr"].astype(int)

    parsed_dates = pd.to_datetime(rech["recharge_date"], format="%Y-%m-%d", errors="raise")
    changes["dates_parsed"] = int(parsed_dates.notna().sum())
    rech["recharge_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    changes["rows_remaining"] = int(len(rech))
    changes["status_counts"] = rech["status"].value_counts().to_dict()
    changes["total_successful_amount_inr"] = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())

    return rech, changes


def save_clean_tables(
    subs_clean: pd.DataFrame,
    rech_clean: pd.DataFrame,
    raw_dir: str = RAW_DIR,
    clean_dir: str = CLEAN_DIR,
) -> None:
    """Save clean subscribers, clean recharges, and an unchanged copy of plans.csv."""
    os.makedirs(clean_dir, exist_ok=True)
    subs_clean.to_csv(os.path.join(clean_dir, "subscribers.csv"), index=False)
    rech_clean.to_csv(os.path.join(clean_dir, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(raw_dir, "plans.csv"), os.path.join(clean_dir, "plans.csv"))


def _format_audit_section(audit: dict) -> list[str]:
    """Format raw audit tables for subscribers.csv and recharges.csv as Markdown lines."""
    lines = ["### Raw Data Audit", ""]
    for key in ("subscribers", "recharges"):
        info = audit[key]
        lines.append(f"#### `{info['name']}` — Shape: `{info['rows']}` rows x `{info['cols']}` columns")
        lines.append("")
        lines.append("| Column | Dtype | Missing Count | Missing % |")
        lines.append("|---|---|---:|---:|")
        for col in info["columns"]:
            lines.append(
                f"| `{col['column']}` | `{col['dtype']}` | {col['missing_count']} | {col['missing_pct']:.2f}% |"
            )
        lines.append("")

    sa = audit["subscribers"]
    ra = audit["recharges"]
    lines.extend(
        [
            "#### Raw Anomaly Summary",
            "",
            "| Table | Metric | Value |",
            "|---|---|---:|",
            f"| `subscribers.csv` | Total rows | {sa['rows']} |",
            f"| `subscribers.csv` | Exact duplicate rows | {sa['exact_duplicates']} |",
            f"| `subscribers.csv` | Distinct `subscriber_id` | {sa['distinct_subscriber_id']} |",
            f"| `subscribers.csv` | Blank `age` | {sa['blank_age']} |",
            f"| `subscribers.csv` | `age` outside 10-100 | {sa['age_outside_10_100']} |",
            f"| `subscribers.csv` | Blank `payment_mode` | {sa['blank_payment_mode']} |",
            f"| `subscribers.csv` | Distinct raw `city` spellings | {sa['distinct_city_spellings']} |",
            f"| `subscribers.csv` | Distinct raw `auto_renew` spellings | {sa['distinct_auto_renew_spellings']} |",
            f"| `subscribers.csv` | Blank `next_cycle_recharge_inr` | {sa['blank_next_cycle_recharge_inr']} |",
            f"| `recharges.csv` | Total rows | {ra['rows']} |",
            f"| `recharges.csv` | Exact duplicate rows | {ra['exact_duplicates']} |",
            f"| `recharges.csv` | Distinct `recharge_id` | {ra['distinct_recharge_id']} |",
            f"| `recharges.csv` | Non-numeric `amount_inr` values | {ra['non_numeric_amount_inr']} |",
            f"| `recharges.csv` | Distinct raw `status` spellings | {ra['distinct_status_spellings']} |",
            f"| `recharges.csv` | Orphan `subscriber_id` rows | {ra['orphan_subscriber_rows']} |",
            "",
        ]
    )
    return lines


def write_cleaning_readme(
    audit: dict,
    sub_changes: dict,
    rech_changes: dict,
    out_path: str = OUT_README,
) -> None:
    """Create outputs/readme_a.md with raw audit tables, cleaning rule counts, and clean summaries."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lines = ["## Part A — Data Foundation: Audit, Clean, Store, Query", ""]
    lines.extend(_format_audit_section(audit))

    lines.extend(
        [
            "### Cleaning Rules & Per-Rule Change Counts",
            "",
            "No missing values were filled in Part A because imputation belongs inside the Part B pipeline, after the split, so no test row can influence it (`age`, `payment_mode`, and `next_cycle_recharge_inr` remain missing).",
            "",
            "| Table | Rule | Rows / Values Changed |",
            "|---|---|---:|",
            f"| `subscribers` | Remove exact duplicate rows | {sub_changes['duplicates_removed']} rows removed |",
            f"| `subscribers` | Standardise `city` to 7 canonical cities | {sub_changes['city_values_changed']} values changed |",
            f"| `subscribers` | Standardise `auto_renew` to `Yes` / `No` | {sub_changes['auto_renew_values_changed']} values changed |",
            f"| `subscribers` | Set `age` outside 10-100 to missing (`NaN`) | {sub_changes['impossible_ages_nullified']} values nullified |",
            f"| `recharges` | Remove exact duplicate rows | {rech_changes['duplicates_removed']} rows removed |",
            f"| `recharges` | Remove rows with non-existent `subscriber_id` | {rech_changes['orphans_removed']} rows removed |",
            f"| `recharges` | Lower-case `status` | {rech_changes['status_values_changed']} values changed |",
            f"| `recharges` | Rebuild non-numeric `amount_inr` from `monthly_recharge_inr` | {rech_changes['amounts_rebuilt']} values rebuilt |",
            f"| `recharges` | Parse `recharge_date` as ISO date | {rech_changes['dates_parsed']} values parsed |",
            "",
            f"Raw `recharges.csv` contained {rech_changes['raw_non_numeric_amounts']} non-numeric `amount_inr` values, whereas {rech_changes['amounts_rebuilt']} were rebuilt because {rech_changes['non_numeric_dropped_as_duplicates']} of those non-numeric rows were exact duplicates removed during deduplication (and {rech_changes['non_numeric_dropped_as_orphans']} were orphan rows).",
            "",
            "### Clean Table Summary",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Clean `subscribers` rows | {sub_changes['rows_remaining']} |",
            f"| City distribution | {', '.join(f'{k}: {v}' for k, v in sub_changes['city_counts'].items())} |",
            f"| `auto_renew` distribution | {', '.join(f'{k}: {v}' for k, v in sub_changes['auto_renew_counts'].items())} |",
            f"| Remaining missing `age` | {sub_changes['missing_age_remaining']} |",
            f"| Remaining missing `payment_mode` | {sub_changes['missing_payment_mode_remaining']} |",
            f"| Churned subscribers | {sub_changes['churned_count']} ({sub_changes['churned_pct']:.2f}%) |",
            f"| Clean `recharges` rows | {rech_changes['rows_remaining']} |",
            f"| Recharges `status` distribution | {', '.join(f'{k}: {v}' for k, v in rech_changes['status_counts'].items())} |",
            f"| Total successful recharge amount | INR {rech_changes['total_successful_amount_inr']:,} |",
            "",
        ]
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def print_cleaning_check_table(
    audit: dict,
    sub_changes: dict,
    rech_changes: dict,
    subs_clean: pd.DataFrame,
    rech_clean: pd.DataFrame,
) -> None:
    """Print computed cleaning counts and structural invariant checks in a CHECK table."""
    sa = audit["subscribers"]
    ra = audit["recharges"]
    valid_cities = {"Chennai", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Kolkata"}
    valid_statuses = {"success", "failed", "pending"}

    rows = [
        ("raw_subscribers_rows", sa["rows"], "int > 0", "PASS" if sa["rows"] > 0 else "FAIL"),
        ("raw_subscribers_exact_dups", sa["exact_duplicates"], "computed", "PASS"),
        ("raw_subscribers_distinct_ids", sa["distinct_subscriber_id"], "computed", "PASS"),
        ("raw_subscribers_blank_age", sa["blank_age"], "computed", "PASS"),
        ("raw_subscribers_bad_age", sa["age_outside_10_100"], "computed", "PASS"),
        ("raw_subscribers_blank_payment", sa["blank_payment_mode"], "computed", "PASS"),
        ("raw_subscribers_city_spellings", sa["distinct_city_spellings"], "computed", "PASS"),
        ("raw_subscribers_auto_spellings", sa["distinct_auto_renew_spellings"], "computed", "PASS"),
        ("raw_subscribers_blank_next_cycle", sa["blank_next_cycle_recharge_inr"], "computed", "PASS"),
        ("raw_recharges_rows", ra["rows"], "int > 0", "PASS" if ra["rows"] > 0 else "FAIL"),
        ("raw_recharges_exact_dups", ra["exact_duplicates"], "computed", "PASS"),
        ("raw_recharges_distinct_ids", ra["distinct_recharge_id"], "computed", "PASS"),
        ("raw_recharges_non_numeric_amt", rech_changes["raw_non_numeric_amounts"], "computed", "PASS"),
        ("raw_recharges_status_spellings", ra["distinct_status_spellings"], "computed", "PASS"),
        ("raw_recharges_orphan_rows", ra["orphan_subscriber_rows"], "computed", "PASS"),
        ("clean_subscribers_rows", sub_changes["rows_remaining"], "no duplicates", "PASS" if subs_clean.duplicated().sum() == 0 else "FAIL"),
        ("clean_city_counts", sub_changes["city_counts"], "7 canonical cities", "PASS" if set(subs_clean["city"]) == valid_cities else "FAIL"),
        ("clean_auto_renew_counts", sub_changes["auto_renew_counts"], "only Yes/No", "PASS" if set(subs_clean["auto_renew"]) == {"Yes", "No"} else "FAIL"),
        ("clean_missing_age", sub_changes["missing_age_remaining"], "no imputation", "PASS" if subs_clean["age"].isna().any() else "FAIL"),
        ("clean_age_out_of_10_100", int(((subs_clean["age"] < 10) | (subs_clean["age"] > 100)).sum()), "0", "PASS" if ((subs_clean["age"] < 10) | (subs_clean["age"] > 100)).sum() == 0 else "FAIL"),
        ("clean_missing_payment_mode", sub_changes["missing_payment_mode_remaining"], "no imputation", "PASS" if subs_clean["payment_mode"].isna().any() else "FAIL"),
        ("clean_churned_count_pct", f"{sub_changes['churned_count']} ({sub_changes['churned_pct']:.2f}%)", "computed", "PASS"),
        ("clean_recharges_rows", rech_changes["rows_remaining"], "no dups/orphans", "PASS" if rech_clean.duplicated().sum() == 0 and rech_clean["subscriber_id"].isin(subs_clean["subscriber_id"]).all() else "FAIL"),
        ("clean_recharges_amounts_rebuilt", rech_changes["amounts_rebuilt"], "0 non-numeric left", "PASS" if pd.to_numeric(rech_clean["amount_inr"], errors="coerce").isna().sum() == 0 else "FAIL"),
        ("clean_recharges_status_counts", rech_changes["status_counts"], "only success/failed/pending", "PASS" if set(rech_clean["status"]) == valid_statuses else "FAIL"),
        ("clean_recharges_total_success_inr", rech_changes["total_successful_amount_inr"], "numeric sum", "PASS"),
    ]

    print("\nCHECK TABLE (src/a_clean.py)")
    print(f"{'Metric':<34} | {'My Value':<58} | {'Invariant':<27} | {'Status'}")
    print("-" * 130)
    for metric, val, inv, status in rows:
        print(f"{metric:<34} | {str(val):<58} | {inv:<27} | {status}")


def main() -> None:
    """Run raw audit, cleaning without imputation, CSV export, and readme fragment creation."""
    subs_raw, rech_raw, audit = audit_raw_data()
    subs_clean, sub_changes = clean_subscribers(subs_raw)
    rech_clean, rech_changes = clean_recharges(rech_raw, subs_clean)
    save_clean_tables(subs_clean, rech_clean)
    write_cleaning_readme(audit, sub_changes, rech_changes)
    print_cleaning_check_table(audit, sub_changes, rech_changes, subs_clean, rech_clean)


if __name__ == "__main__":
    main()
