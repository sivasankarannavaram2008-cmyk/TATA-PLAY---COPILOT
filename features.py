"""Shared feature engineering for churn modeling (Part B) and retention briefs (Part D)."""
from __future__ import annotations

import numpy as np
import pandas as pd


ASOF_DATE = "2026-03-31"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LEAKAGE_NUMERIC_FEATURES = ["next_cycle_recharge_inr"]
LEAKAGE_CATEGORICAL_FEATURES = ["closure_request_logged"]
LEAKAGE_FEATURES = LEAKAGE_CATEGORICAL_FEATURES + LEAKAGE_NUMERIC_FEATURES


def build_features(
    subscribers_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    asof: str = ASOF_DATE,
) -> pd.DataFrame:
    """Build the 16 non-leaky churn features for one subscriber row or a full table."""
    asof_ts = pd.Timestamp(asof)
    subs = subscribers_df.replace({None: np.nan}).copy()

    if recharges_df is None or len(recharges_df) == 0:
        agg = pd.DataFrame(
            columns=["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]
        )
    else:
        rech = recharges_df.replace({None: np.nan}).copy()
        rech["recharge_date"] = pd.to_datetime(rech["recharge_date"], errors="coerce")
        rech = rech.loc[rech["recharge_date"].notna() & (rech["recharge_date"] <= asof_ts)].copy()
        rech["status_norm"] = rech["status"].astype(str).str.strip().str.lower()
        rech["is_success"] = (rech["status_norm"] == "success").astype(int)
        rech["is_failed"] = (rech["status_norm"] == "failed").astype(int)
        rech["success_date"] = rech["recharge_date"].where(rech["status_norm"] == "success")

        if len(rech) == 0:
            agg = pd.DataFrame(
                columns=["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]
            )
        else:
            agg = rech.groupby("subscriber_id", as_index=False).agg(
                n_success_6m=("is_success", "sum"),
                n_failed_6m=("is_failed", "sum"),
                last_success_date=("success_date", "max"),
            )
            agg["recency_days"] = (asof_ts - agg["last_success_date"]).dt.days
            agg = agg.drop(columns=["last_success_date"])

    merged = subs.merge(agg, on="subscriber_id", how="left")
    merged.index = subs.index

    merged["n_success_6m"] = merged["n_success_6m"].fillna(0).astype(int)
    merged["n_failed_6m"] = merged["n_failed_6m"].fillna(0).astype(int)
    merged["recency_days"] = pd.to_numeric(merged["recency_days"], errors="coerce")

    for col in NUMERIC_FEATURES:
        if col not in ("n_success_6m", "n_failed_6m"):
            merged[col] = pd.to_numeric(merged[col], errors="coerce")

    return merged[ALL_FEATURES].copy()


def build_leaky_features(
    subscribers_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    asof: str = ASOF_DATE,
) -> pd.DataFrame:
    """Build the 16 features plus the 2 post-cutoff leakage columns for the leakage experiment only."""
    base = build_features(subscribers_df, recharges_df, asof=asof)
    subs = subscribers_df.replace({None: np.nan})
    base["closure_request_logged"] = subs["closure_request_logged"].values
    base["next_cycle_recharge_inr"] = pd.to_numeric(
        subs["next_cycle_recharge_inr"], errors="coerce"
    ).values
    return base
