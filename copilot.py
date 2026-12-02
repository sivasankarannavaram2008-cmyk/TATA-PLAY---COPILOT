"""Part D (Task 5): Retention Copilot combining SQLite, churn model, segments, Chroma RAG, and Pydantic."""
from __future__ import annotations

import glob
import json
import os
import sqlite3
import sys
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

sys.path.insert(0, os.getcwd())
import features
import llm_client
import mock_llm
from src import d_rag


DB_PATH = os.path.join("data", "tataplay.db")
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
SEGMENTS_PATH = os.path.join("outputs", "segments.csv")
PRIORITY_PATH = os.path.join("outputs", "retention_priority.csv")
POLICIES_DIR = os.path.join("data", "policies")
OUT_BRIEFS = os.path.join("outputs", "retention_briefs.jsonl")
OUT_METRICS = os.path.join("outputs", "part_d_metrics.json")
OUT_README_D = os.path.join("outputs", "readme_d.md")

BRIEF_SECTION_HEADER = "### 5. Retention Copilot (`copilot.py`)"


class RetentionBrief(BaseModel):
    """Validated retention brief schema for a priority subscriber."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob: float) -> str:
    """Map churn probability to High (>=0.40), Medium (>=0.20), or Low."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def expected_policy_action(risk_band: str, tenure_months: int, failed_recharges_6m: int) -> str:
    """Return the expected retention action keyword phrase implied by retention_offers_policy.txt."""
    if risk_band == "High" and failed_recharges_6m >= 3:
        return "auto-renew setup call"
    if risk_band == "High" and tenure_months >= 12:
        return "loyalty discount of 15 percent"
    if risk_band == "High":
        return "free add-on pack for 2 months"
    return "No retention offer applies"


def load_subscriber_from_db(
    subscriber_id: str,
    db_path: str = DB_PATH,
    asof: str = features.ASOF_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Query subscriber row, tenure_months, failed recharge count, and recharges as of 2026-03-31 from SQLite."""
    with sqlite3.connect(db_path) as conn:
        sub_df = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        if len(sub_df) != 1:
            raise ValueError(f"Expected 1 row in SQLite for {subscriber_id}, got {len(sub_df)}.")

        sql_stats = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE WHEN LOWER(r.status) = 'failed' AND r.recharge_date <= ? THEN 1 ELSE 0 END), 0) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
            params=(asof, subscriber_id),
        )
        rech_df = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ? AND recharge_date <= ?",
            conn,
            params=(subscriber_id, asof),
        )

    sub_df = sub_df.replace({None: np.nan})
    rech_df = rech_df.replace({None: np.nan})
    tenure_int = int(sql_stats.loc[0, "tenure_months"])
    n_failed_int = int(sql_stats.loc[0, "n_failed_6m"])
    return sub_df, rech_df, tenure_int, n_failed_int


def build_brief(
    subscriber_id: str,
    model=None,
    seg_df: pd.DataFrame | None = None,
    priority_df: pd.DataFrame | None = None,
    collection=None,
    valid_policy_files: set[str] | None = None,
) -> dict:
    """Build and validate a retention brief for one subscriber from SQLite, model, segments, and RAG."""
    if model is None:
        model = joblib.load(MODEL_PATH)
    if seg_df is None:
        seg_df = pd.read_csv(SEGMENTS_PATH)
    if priority_df is None:
        priority_df = pd.read_csv(PRIORITY_PATH)
    if collection is None:
        collection, _ = d_rag.build_policy_collection(POLICIES_DIR, size=400, overlap=60)
    if valid_policy_files is None:
        valid_policy_files = {
            os.path.basename(p) for p in glob.glob(os.path.join(POLICIES_DIR, "*.txt"))
        }

    sub_df, rech_df, tenure_int, n_failed_int = load_subscriber_from_db(subscriber_id)
    X_row = features.build_features(sub_df, rech_df, asof=features.ASOF_DATE).replace({None: np.nan})
    if int(X_row.loc[0, "tenure_months"]) != tenure_int or int(X_row.loc[0, "n_failed_6m"]) != n_failed_int:
        raise AssertionError(f"Feature mismatch with SQL aggregates for {subscriber_id}.")

    rescore_prob = float(model.predict_proba(X_row)[:, 1][0])
    pri_match = priority_df.loc[priority_df["subscriber_id"] == subscriber_id]
    if len(pri_match) == 1:
        file_prob = float(pri_match["churn_probability"].iloc[0])
        prob_diff = abs(rescore_prob - file_prob)
        if prob_diff >= 1e-4:
            raise AssertionError(
                f"Re-scored probability ({rescore_prob:.6f}) differs from file ({file_prob:.6f}) for {subscriber_id}."
            )
        churn_prob = file_prob
    else:
        prob_diff = 0.0
        churn_prob = rescore_prob

    risk_band = derive_risk_band(churn_prob)
    segment_name = str(
        seg_df.loc[seg_df["subscriber_id"] == subscriber_id, "segment_name"].iloc[0]
    )

    query = (
        f"retention offer for a {risk_band} risk subscriber with {tenure_int} months tenure "
        f"and {n_failed_int} failed recharges"
    )
    chunks = d_rag.retrieve(collection, query, k=3)
    ctx_block = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    sys_msg = (
        "RETENTION BRIEF. Reply with one JSON object only using only the policy context.\n"
        + parser.get_format_instructions()
    )
    user_msg = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_int}\n"
        f"failed_recharges_6m: {n_failed_int}\n"
        f"segment: {segment_name}\n\n"
        "POLICY CONTEXT:\n"
        f"{ctx_block}"
    )

    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    brief_obj = None
    attempts = 0
    for _ in range(3):
        attempts += 1
        reply = llm_client.call_llm(msgs)
        try:
            candidate = parser.parse(reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: got {candidate.subscriber_id}, expected {subscriber_id}")
            if candidate.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: got {candidate.risk_band}, expected {risk_band}")
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(f"policy_source '{candidate.policy_source}' is not a valid policy file")
            brief_obj = candidate
            break
        except (OutputParserException, ValueError) as exc:
            msgs.append({"role": "assistant", "content": reply})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to generate a valid RetentionBrief for {subscriber_id} after 3 attempts.")

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": churn_prob,
        "rescore_probability": rescore_prob,
        "prob_abs_diff": prob_diff,
        "risk_band": risk_band,
        "tenure_months": tenure_int,
        "failed_recharges_6m": n_failed_int,
        "segment": segment_name,
    }
    return {
        "facts": facts,
        "brief": brief_obj.model_dump(),
        "attempts": attempts,
    }


def run_all_briefs() -> dict:
    """Generate, validate, and persist retention briefs for all 15 priority subscribers."""
    model = joblib.load(MODEL_PATH)
    seg_df = pd.read_csv(SEGMENTS_PATH)
    priority_df = pd.read_csv(PRIORITY_PATH)
    collection, _ = d_rag.build_policy_collection(POLICIES_DIR, size=400, overlap=60)
    valid_policy_files = {
        os.path.basename(p) for p in glob.glob(os.path.join(POLICIES_DIR, "*.txt"))
    }

    mock_llm.reset()
    llm_client.reset_stats()

    results = []
    for sid in priority_df["subscriber_id"]:
        results.append(
            build_brief(
                str(sid),
                model=model,
                seg_df=seg_df,
                priority_df=priority_df,
                collection=collection,
                valid_policy_files=valid_policy_files,
            )
        )

    os.makedirs(os.path.dirname(OUT_BRIEFS), exist_ok=True)
    with open(OUT_BRIEFS, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps({"facts": item["facts"], "brief": item["brief"]}) + "\n")

    stats = llm_client.get_stats()
    risk_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}
    rule_all_ok = True
    all_retention_src = True
    max_prob_diff = 0.0

    for item in results:
        facts = item["facts"]
        brief = item["brief"]
        rb = brief["risk_band"]
        act = brief["recommended_action"]
        risk_counts[rb] = risk_counts.get(rb, 0) + 1
        action_counts[act] = action_counts.get(act, 0) + 1
        max_prob_diff = max(max_prob_diff, facts["prob_abs_diff"])

        exp_phrase = expected_policy_action(
            facts["risk_band"], facts["tenure_months"], facts["failed_recharges_6m"]
        )
        if exp_phrase.lower() not in act.lower():
            rule_all_ok = False
        if brief["policy_source"] != "retention_offers_policy.txt":
            all_retention_src = False

    return {
        "n_briefs": len(results),
        "valid_briefs": len(results),
        "max_prob_diff": float(max_prob_diff),
        "risk_band_counts": risk_counts,
        "action_counts": action_counts,
        "all_follow_policy_rule": rule_all_ok,
        "all_source_retention_policy": all_retention_src,
        "rate_limits_recovered": int(stats["rate_limit_retries"]),
        "briefs": results,
    }


def update_outputs(res: dict) -> None:
    """Update outputs/part_d_metrics.json and outputs/readme_d.md with Task 5 Retention Copilot results."""
    os.makedirs("outputs", exist_ok=True)
    metrics = {}
    if os.path.exists(OUT_METRICS):
        with open(OUT_METRICS, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    metrics["task5_copilot"] = {
        k: v for k, v in res.items() if k != "briefs"
    }
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    existing = ""
    if os.path.exists(OUT_README_D):
        with open(OUT_README_D, "r", encoding="utf-8") as f:
            existing = f.read()
        if BRIEF_SECTION_HEADER in existing:
            existing = existing.split(BRIEF_SECTION_HEADER)[0].rstrip() + "\n\n"
        elif existing and not existing.endswith("\n\n"):
            existing = existing.rstrip() + "\n\n"

    lines = [
        BRIEF_SECTION_HEADER,
        "",
        f"- **Valid & consistent briefs:** {res['valid_briefs']} / {res['n_briefs']} (max model re-score diff: `{res['max_prob_diff']:.2e}`).",
        f"- **Risk band counts:** {', '.join(f'{k}: {v}' for k, v in res['risk_band_counts'].items())}.",
        "",
        "#### Recommended Action Counts",
        "",
        "| Recommended Action | Count |",
        "|---|---:|",
    ]
    for act, cnt in res["action_counts"].items():
        lines.append(f"| {act} | {cnt} |")

    lines.extend(
        [
            "",
            "#### Policy Offer Rule Verification (All 15 Priority Subscribers)",
            "",
            "| Subscriber ID | Prob | Risk Band | Tenure (mo) | Failed (6m) | Segment | Recommended Action | Policy Source |",
            "|---|---:|---|---:|---:|---|---|---|",
        ]
    )
    for item in res["briefs"]:
        fc = item["facts"]
        br = item["brief"]
        lines.append(
            f"| {fc['subscriber_id']} | {fc['churn_probability']:.4f} | {br['risk_band']} | {fc['tenure_months']} | "
            f"{fc['failed_recharges_6m']} | {fc['segment']} | {br['recommended_action']} | `{br['policy_source']}` |"
        )
    lines.append("")

    with open(OUT_README_D, "w", encoding="utf-8") as f:
        f.write(existing + "\n".join(lines))


def main() -> None:
    """Run retention brief generation for all 15 priority subscribers and print summary."""
    res = run_all_briefs()
    update_outputs(res)

    print("=== Task 5: Retention Copilot Briefs (15 Priority Subscribers) ===")
    print(f"Valid & consistent briefs: {res['valid_briefs']}/{res['n_briefs']} | max_prob_diff={res['max_prob_diff']:.2e}")
    print(f"Risk band counts: {res['risk_band_counts']}")
    print("Action counts:")
    for act, cnt in res["action_counts"].items():
        print(f"  {cnt}x | {act}")
    print("\nPer-subscriber verification:")
    for item in res["briefs"]:
        fc = item["facts"]
        br = item["brief"]
        print(
            f"  {fc['subscriber_id']} | p={fc['churn_probability']:.4f} ({br['risk_band']:<6}) | "
            f"ten={fc['tenure_months']:>2} | fail={fc['failed_recharges_6m']} | "
            f"{br['policy_source']} | {br['recommended_action']}"
        )


if __name__ == "__main__":
    main()
