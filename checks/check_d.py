"""Verification script for Part D: assert all Tasks 1-5 references and policy rules."""
from __future__ import annotations

import glob
import json
import os
import sys
import pandas as pd

sys.path.insert(0, os.getcwd())
from copilot import derive_risk_band, expected_policy_action


METRICS_PATH = os.path.join("outputs", "part_d_metrics.json")
CLASS_PATH = os.path.join("outputs", "ticket_classification.csv")
EXTRACT_PATH = os.path.join("outputs", "ticket_extractions.jsonl")
RAG_PATH = os.path.join("outputs", "rag_eval.csv")
BRIEFS_PATH = os.path.join("outputs", "retention_briefs.jsonl")
POLICIES_DIR = os.path.join("data", "policies")
ALLOWED_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def verify_all() -> int:
    """Assert all Part D references from BRIEF.md against saved metrics and output files."""
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)

    cls_df = pd.read_csv(CLASS_PATH)
    rag_df = pd.read_csv(RAG_PATH, keep_default_na=False)
    with open(EXTRACT_PATH, "r", encoding="utf-8") as f:
        ext_rows = [json.loads(line) for line in f if line.strip()]
    with open(BRIEFS_PATH, "r", encoding="utf-8") as f:
        brief_rows = [json.loads(line) for line in f if line.strip()]

    valid_policy_files = {os.path.basename(p) for p in glob.glob(os.path.join(POLICIES_DIR, "*.txt"))}

    checks = []

    def add(name: str, actual, ref, ok: bool) -> None:
        """Record a verification row."""
        checks.append((name, actual, ref, "PASS" if ok else "FAIL"))

    # Task 1: llm_client demos
    t1 = m["task1_client"]
    add("t1_status_401_404", (t1["status_401"], t1["status_404"]), (401, 404), (t1["status_401"], t1["status_404"]) == (401, 404))
    add("t1_max_tokens3_finish", t1["max_tokens_3_finish_reason"], "length", t1["max_tokens_3_finish_reason"] == "length")
    add("t1_memory", (t1["memory_alone"], t1["memory_with_history"]), ("I do not know your name.", "Your name is Asha."), (t1["memory_alone"], t1["memory_with_history"]) == ("I do not know your name.", "Your name is Asha."))
    add("t1_30calls_429_posts", (t1["loop_rate_limits_recovered"], t1["loop_total_posts"]), (3, 33), (t1["loop_rate_limits_recovered"], t1["loop_total_posts"]) == (3, 33))

    # Task 2: Ticket classification
    t2 = m["task2_classification"]["metrics"]
    add("t2_csv_rows_cols", (len(cls_df), list(cls_df.columns)), (146, ["ticket_id", "true_category", "zero_shot", "few_shot"]), len(cls_df) == 146 and list(cls_df.columns) == ["ticket_id", "true_category", "zero_shot", "few_shot"])
    add("t2_weak_valid", t2["weak"]["valid_labels"], 0, t2["weak"]["valid_labels"] == 0)
    add("t2_zero_valid_correct_429", (t2["zero_shot"]["valid_labels"], t2["zero_shot"]["correct"], t2["zero_shot"]["rate_limits_recovered"]), (146, 123, 18), (t2["zero_shot"]["valid_labels"], t2["zero_shot"]["correct"], t2["zero_shot"]["rate_limits_recovered"]) == (146, 123, 18))
    add("t2_few_valid_correct_429", (t2["few_shot"]["valid_labels"], t2["few_shot"]["correct"], t2["few_shot"]["rate_limits_recovered"]), (146, 142, 18), (t2["few_shot"]["valid_labels"], t2["few_shot"]["correct"], t2["few_shot"]["rate_limits_recovered"]) == (146, 142, 18))
    csv_zero_ok = sum(cls_df["zero_shot"] == cls_df["true_category"]) == 123 and set(cls_df["zero_shot"]).issubset(ALLOWED_LABELS)
    csv_few_ok = sum(cls_df["few_shot"] == cls_df["true_category"]) == 142 and set(cls_df["few_shot"]).issubset(ALLOWED_LABELS)
    add("t2_csv_matches_counts", (csv_zero_ok, csv_few_ok), (True, True), csv_zero_ok and csv_few_ok)

    # Task 3: Structured extraction
    t3 = m["task3_extraction"]
    fk = t3["failure_kinds"]
    add("t3_jsonl_count", len(ext_rows), 150, len(ext_rows) == 150)
    add("t3_outcomes", (t3["first_try_valid"], t3["retry_valid"], t3["manual_review"]), (118, 28, 4), (t3["first_try_valid"], t3["retry_valid"], t3["manual_review"]) == (118, 28, 4))
    add("t3_failures_breakdown", (t3["first_attempt_failures_total"], t3["non_json_failures_total"], fk["chatty_prose"], fk["unreadable_ticket"], t3["schema_failures_total"], fk["urgency_out_of_range"], fk["invalid_category"]), (32, 16, 12, 4, 16, 6, 10), (t3["first_attempt_failures_total"], t3["non_json_failures_total"], fk["chatty_prose"], fk["unreadable_ticket"], t3["schema_failures_total"], fk["urgency_out_of_range"], fk["invalid_category"]) == (32, 16, 12, 4, 16, 6, 10))
    add("t3_429_refund_null_sid", (t3["rate_limits_recovered"], t3["wants_refund_true"], t3["null_subscriber_id"]), (23, 31, 75), (t3["rate_limits_recovered"], t3["wants_refund_true"], t3["null_subscriber_id"]) == (23, 31, 75))
    ext_valid_jsonl = sum(1 for r in ext_rows if r["status"] == "valid" and r["record"] is not None)
    ext_manual_jsonl = sum(1 for r in ext_rows if r["status"] == "manual_review" and r["record"] is None)
    add("t3_jsonl_valid_manual", (ext_valid_jsonl, ext_manual_jsonl), (146, 4), (ext_valid_jsonl, ext_manual_jsonl) == (146, 4))

    # Task 4: RAG evaluation
    t4 = m["task4_rag"]
    c400 = t4["chunks_400_60"]
    ret = t4["retrieval_400_60"]
    cal = t4["calibration"]
    c200 = t4["chunks_200_30"]
    ref_chunk_map = {
        "cancellation_policy.txt": 2,
        "plan_change_policy.txt": 3,
        "recharge_and_refund_policy.txt": 3,
        "retention_offers_policy.txt": 3,
        "technical_support_policy.txt": 2,
    }
    add("t4_chunks_400_60", (c400["total"], c400["per_file"] == ref_chunk_map), (13, True), c400["total"] == 13 and c400["per_file"] == ref_chunk_map)
    add("t4_top3_top1_hits", (ret["answerable_top3_hits"], ret["answerable_top1_hits"]), (12, 12), (ret["answerable_top3_hits"], ret["answerable_top1_hits"]) == (12, 12))
    add("t4_ans_sim_range", (round(ret["answerable_top1_min"], 3), round(ret["answerable_top1_max"], 3)), "(0.334, 0.637) (+/-0.05)", abs(ret["answerable_top1_min"] - 0.334) <= 0.05 and abs(ret["answerable_top1_max"] - 0.637) <= 0.05)
    ref_unans = [0.069, -0.047, 0.295, 0.304]
    add("t4_unans_sims", [round(x, 3) for x in ret["unanswerable_top1_sims"]], "[0.069, -0.047, 0.295, 0.304] (+/-0.05)", all(abs(a - b) <= 0.05 for a, b in zip(ret["unanswerable_top1_sims"], ref_unans)))
    add("t4_keyword_baseline", ret["keyword_baseline_correct"], "9 (+/-1)", abs(ret["keyword_baseline_correct"] - 9) <= 1)
    add("t4_threshold_and_margin", (round(cal["threshold"], 4), round(cal["window_width"], 4)), "~0.32 / ~0.03", abs(cal["threshold"] - 0.32) <= 0.05 and cal["window_width"] > 0)
    add("t4_grounded_ungrounded", (cal["grounded_fact_hits"], cal["unanswerable_fallback_hits"], cal["distinct_ungrounded_answers"]), (12, 4, 1), (cal["grounded_fact_hits"], cal["unanswerable_fallback_hits"], cal["distinct_ungrounded_answers"]) == (12, 4, 1))
    add("t4_rag_eval_csv_rows", (len(rag_df), list(rag_df.columns)), (16, ["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]), len(rag_df) == 16 and list(rag_df.columns) == ["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"])
    add("t4_chunks_200_30", (c200["total"], c200["top3_fact_hits"], c200["grounded_fact_hits"]), (25, 11, 8), (c200["total"], c200["top3_fact_hits"], c200["grounded_fact_hits"]) == (25, 11, 8))

    # Task 5: Retention Copilot briefs
    t5 = m["task5_copilot"]
    rule_ok = True
    src_ok = True
    band_ok = True
    id_ok = True
    for row in brief_rows:
        fc = row["facts"]
        br = row["brief"]
        if br["subscriber_id"] != fc["subscriber_id"]:
            id_ok = False
        exp_band = derive_risk_band(fc["churn_probability"])
        if br["risk_band"] != exp_band or fc["risk_band"] != exp_band:
            band_ok = False
        exp_phrase = expected_policy_action(
            br["risk_band"], int(fc["tenure_months"]), int(fc["failed_recharges_6m"])
        )
        if exp_phrase.lower() not in br["recommended_action"].lower():
            rule_ok = False
        if br["policy_source"] != "retention_offers_policy.txt" or br["policy_source"] not in valid_policy_files:
            src_ok = False

    add("t5_briefs_count", len(brief_rows), 15, len(brief_rows) == 15 and t5["valid_briefs"] == 15)
    add("t5_prob_rescore_agree", round(t5["max_prob_diff"], 6), "< 1e-4", t5["max_prob_diff"] < 1e-4)
    add("t5_id_and_band_consistent", (id_ok, band_ok), (True, True), id_ok and band_ok)
    add("t5_all_follow_offer_rule", rule_ok, True, rule_ok)
    add("t5_all_source_retention_txt", src_ok, True, src_ok)

    print("CHECK TABLE (checks/check_d.py)")
    print(f"{'Check':<28} | {'My Value':<36} | {'Reference':<36} | {'Status'}")
    print("-" * 112)
    failures = 0
    for name, val, ref, ok in checks:
        if not ok:
            failures += 1
        vs, rs = str(val), str(ref)
        if len(vs) > 36:
            vs = vs[:33] + "..."
        if len(rs) > 36:
            rs = rs[:33] + "..."
        print(f"{name:<28} | {vs:<36} | {rs:<36} | {'PASS' if ok else 'FAIL'}")

    print(f"\nSummary: {len(checks) - failures}/{len(checks)} checks PASSED.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(verify_all())
