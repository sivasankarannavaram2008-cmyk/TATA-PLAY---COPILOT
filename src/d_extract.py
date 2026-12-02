"""Part D (Task 3): Validated structured ticket extraction with PydanticOutputParser and retry."""
from __future__ import annotations

import json
import os
import sys
from typing import Literal, Optional
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

sys.path.insert(0, os.getcwd())
import llm_client
import mock_llm


TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
OUT_EXTRACTIONS = os.path.join("outputs", "ticket_extractions.jsonl")
OUT_METRICS = os.path.join("outputs", "part_d_metrics.json")
OUT_README_D = os.path.join("outputs", "readme_d.md")

ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}
EXTRACT_SECTION_HEADER = "### 3. Validated Structured Extraction (`TicketRecord`)"


class TicketRecord(BaseModel):
    """Structured schema for a support ticket extraction."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_pydantic_demos() -> list[dict]:
    """Demonstrate Pydantic coercion and ValidationError field/type reporting on three inputs."""
    demos = []

    rec_ok = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=False,
    )
    demos.append(
        {
            "case": 'urgency="3"',
            "outcome": f"coerced to {rec_ok.urgency!r} ({type(rec_ok.urgency).__name__})",
            "field": "urgency",
            "error_type": "none",
        }
    )

    for case_label, kwargs in [
        ("urgency=9", {"subscriber_id": "TP00001", "category": "billing", "urgency": 9, "wants_refund": False}),
        ('category="refund"', {"subscriber_id": "TP00001", "category": "refund", "urgency": 3, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            demos.append(
                {
                    "case": case_label,
                    "outcome": "ValidationError",
                    "field": ".".join(str(x) for x in err["loc"]),
                    "error_type": err["type"],
                }
            )
    return demos


def _classify_first_attempt_failure(raw_reply: str, ticket_text: str) -> str:
    """Categorize a first-attempt parser failure as prose/unreadable or schema violation."""
    try:
        obj = json.loads(raw_reply)
    except json.JSONDecodeError:
        if ticket_text.strip() in ("", "..."):
            return "unreadable_ticket"
        return "chatty_prose"

    if isinstance(obj, dict):
        urg = obj.get("urgency")
        cat = obj.get("category")
        if not isinstance(urg, int) or urg < 1 or urg > 5:
            return "urgency_out_of_range"
        if cat not in ("billing", "signal", "plan_change", "cancellation", "other"):
            return "invalid_category"
    return "other_schema_error"


def extract_all_tickets(tickets_path: str = TICKETS_PATH) -> dict:
    """Run PydanticOutputParser chain over all 150 tickets with up to 2 retries and graceful fallback."""
    tickets = pd.read_csv(tickets_path)
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR. Extract the customer ticket into the required JSON schema.\n{format_instructions}",
            ),
            ("human", "{ticket_text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    last_raw = {"text": ""}

    def invoke_llm_from_prompt(prompt_value) -> str:
        """Convert LangChain PromptValue messages and invoke call_llm, caching raw reply."""
        msgs = [
            {"role": ROLE_MAP.get(m.type, m.type), "content": m.content}
            for m in prompt_value.to_messages()
        ]
        reply = llm_client.call_llm(msgs)
        last_raw["text"] = reply
        return reply

    chain = prompt | invoke_llm_from_prompt | parser

    mock_llm.reset()
    llm_client.reset_stats()

    os.makedirs(os.path.dirname(OUT_EXTRACTIONS), exist_ok=True)
    jsonl_lines = []
    valid_records: list[TicketRecord] = []
    first_try_valid = 0
    retry_valid = 0
    manual_review_count = 0
    failure_kinds = {
        "chatty_prose": 0,
        "unreadable_ticket": 0,
        "urgency_out_of_range": 0,
        "invalid_category": 0,
        "other_schema_error": 0,
    }

    for _, row in tickets.iterrows():
        tid = str(row["ticket_id"])
        ticket_text = str(row["text"])

        prompt_val = prompt.invoke({"ticket_text": ticket_text})
        sys_content = prompt_val.to_messages()[0].content

        attempts = 1
        record_obj: Optional[TicketRecord] = None
        status = "manual_review"

        try:
            record_obj = chain.invoke({"ticket_text": ticket_text})
            status = "valid"
            first_try_valid += 1
        except OutputParserException as first_err:
            bad_reply = last_raw["text"]
            kind = _classify_first_attempt_failure(bad_reply, ticket_text)
            failure_kinds[kind] += 1
            last_err_text = str(first_err)

            retry_msgs = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": ticket_text},
                {"role": "assistant", "content": bad_reply},
                {"role": "user", "content": f"VALIDATION ERROR: {last_err_text}"},
            ]

            for _ in range(2):
                attempts += 1
                retry_reply = llm_client.call_llm(retry_msgs)
                try:
                    record_obj = parser.parse(retry_reply)
                    status = "valid"
                    retry_valid += 1
                    break
                except OutputParserException as next_err:
                    retry_msgs.append({"role": "assistant", "content": retry_reply})
                    retry_msgs.append({"role": "user", "content": f"VALIDATION ERROR: {next_err}"})

        if record_obj is None:
            manual_review_count += 1
            rec_json_str = "null"
        else:
            valid_records.append(record_obj)
            rec_json_str = record_obj.model_dump_json()

        line = (
            f'{{"ticket_id": {json.dumps(tid)}, "status": {json.dumps(status)}, '
            f'"attempts": {attempts}, "record": {rec_json_str}}}'
        )
        jsonl_lines.append(line)

    with open(OUT_EXTRACTIONS, "w", encoding="utf-8") as f:
        f.write("\n".join(jsonl_lines) + "\n")

    stats = llm_client.get_stats()
    non_json_total = failure_kinds["chatty_prose"] + failure_kinds["unreadable_ticket"]
    schema_total = (
        failure_kinds["urgency_out_of_range"]
        + failure_kinds["invalid_category"]
        + failure_kinds["other_schema_error"]
    )
    wants_refund_true = sum(1 for r in valid_records if r.wants_refund)
    null_subscriber_id = sum(1 for r in valid_records if r.subscriber_id is None)

    return {
        "n_tickets": int(len(tickets)),
        "first_try_valid": int(first_try_valid),
        "retry_valid": int(retry_valid),
        "manual_review": int(manual_review_count),
        "first_attempt_failures_total": int(non_json_total + schema_total),
        "non_json_failures_total": int(non_json_total),
        "schema_failures_total": int(schema_total),
        "failure_kinds": failure_kinds,
        "rate_limits_recovered": int(stats["rate_limit_retries"]),
        "total_posts": int(stats["total_posts"]),
        "valid_total": int(len(valid_records)),
        "wants_refund_true": int(wants_refund_true),
        "null_subscriber_id": int(null_subscriber_id),
    }


def update_outputs(demos: list[dict], res: dict) -> None:
    """Update outputs/part_d_metrics.json and outputs/readme_d.md with Task 3 extraction results."""
    os.makedirs("outputs", exist_ok=True)
    metrics = {}
    if os.path.exists(OUT_METRICS):
        with open(OUT_METRICS, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    metrics["task3_extraction"] = {"pydantic_demos": demos, **res}
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    existing = ""
    if os.path.exists(OUT_README_D):
        with open(OUT_README_D, "r", encoding="utf-8") as f:
            existing = f.read()
        if EXTRACT_SECTION_HEADER in existing:
            existing = existing.split(EXTRACT_SECTION_HEADER)[0].rstrip() + "\n\n"
        elif existing and not existing.endswith("\n\n"):
            existing = existing.rstrip() + "\n\n"

    fk = res["failure_kinds"]
    lines = [
        EXTRACT_SECTION_HEADER,
        "",
        "#### Pydantic Validation Checks",
        "",
        "| Input | Outcome | Field | Error Type |",
        "|---|---|---|---|",
    ]
    for d in demos:
        lines.append(f"| `{d['case']}` | {d['outcome']} | `{d['field']}` | `{d['error_type']}` |")

    lines.extend(
        [
            "",
            "#### Extraction Pipeline Outcomes (150 Tickets)",
            "",
            "| Metric | Count |",
            "|---|---:|",
            f"| Valid on first attempt | {res['first_try_valid']} |",
            f"| Valid after one retry | {res['retry_valid']} |",
            f"| `manual_review` after max retries | {res['manual_review']} |",
            f"| Rate limits (429) recovered | {res['rate_limits_recovered']} |",
            f"| Valid records with `wants_refund = true` | {res['wants_refund_true']} |",
            f"| Valid records with `subscriber_id = null` | {res['null_subscriber_id']} |",
            "",
            "#### First-Attempt Failures Breakdown",
            "",
            "| Failure Category | Subtype | Count |",
            "|---|---|---:|",
            f"| Not valid JSON | Chatty prose wrapper | {fk['chatty_prose']} |",
            f"| Not valid JSON | Unreadable ticket (`...`) | {fk['unreadable_ticket']} |",
            f"| Valid JSON breaking schema | `urgency = 7` (out of 1-5) | {fk['urgency_out_of_range']} |",
            f"| Valid JSON breaking schema | Invalid `category` | {fk['invalid_category']} |",
            f"| **Total first-attempt failures** | | **{res['first_attempt_failures_total']}** |",
            "",
        ]
    )

    with open(OUT_README_D, "w", encoding="utf-8") as f:
        f.write(existing + "\n".join(lines))


def print_stage2_report_and_checks(demos: list[dict], res: dict) -> None:
    """Print Pydantic demos, extraction summary, and Stage 2 CHECK table against references."""
    print("=== Pydantic Validation Demos ===")
    for d in demos:
        print(f"  {d['case']:<18} -> {d['outcome']} (field={d['field']}, type={d['error_type']})")

    fk = res["failure_kinds"]
    print("\n=== Extraction Outcomes (150 Tickets) ===")
    print(
        f"  first_try={res['first_try_valid']}, retry_valid={res['retry_valid']}, "
        f"manual_review={res['manual_review']}, 429_recovered={res['rate_limits_recovered']}, "
        f"total_posts={res['total_posts']}"
    )
    print(
        f"  first_attempt_failures={res['first_attempt_failures_total']} "
        f"(non_json={res['non_json_failures_total']} [prose={fk['chatty_prose']}, unreadable={fk['unreadable_ticket']}], "
        f"schema={res['schema_failures_total']} [urgency7={fk['urgency_out_of_range']}, bad_cat={fk['invalid_category']}])"
    )
    print(
        f"  valid_records={res['valid_total']}: wants_refund_true={res['wants_refund_true']}, "
        f"null_subscriber_id={res['null_subscriber_id']}"
    )

    checks = [
        ("valid_first_try", res["first_try_valid"], 118),
        ("valid_after_retry", res["retry_valid"], 28),
        ("manual_review", res["manual_review"], 4),
        ("first_attempt_failures", res["first_attempt_failures_total"], 32),
        ("non_json_total", res["non_json_failures_total"], 16),
        ("non_json_prose", fk["chatty_prose"], 12),
        ("non_json_unreadable", fk["unreadable_ticket"], 4),
        ("schema_breaks_total", res["schema_failures_total"], 16),
        ("schema_urgency_7", fk["urgency_out_of_range"], 6),
        ("schema_bad_category", fk["invalid_category"], 10),
        ("rate_limits_recovered", res["rate_limits_recovered"], 23),
        ("wants_refund_true", res["wants_refund_true"], 31),
        ("null_subscriber_id", res["null_subscriber_id"], 75),
    ]

    print("\nCHECK TABLE (Part D — Stage 2)")
    print(f"{'Check':<26} | {'My Value':<12} | {'Reference':<12} | {'Status'}")
    print("-" * 62)
    fails = 0
    for name, val, ref in checks:
        ok = val == ref
        if not ok:
            fails += 1
        print(f"{name:<26} | {str(val):<12} | {str(ref):<12} | {'PASS' if ok else 'FAIL'}")
    print(f"\nStage 2 Summary: {len(checks) - fails}/{len(checks)} checks PASSED.")


def main() -> None:
    """Run Task 3 Pydantic demos and 150-ticket extraction pipeline."""
    demos = run_pydantic_demos()
    res = extract_all_tickets()
    update_outputs(demos, res)
    print_stage2_report_and_checks(demos, res)


if __name__ == "__main__":
    main()
