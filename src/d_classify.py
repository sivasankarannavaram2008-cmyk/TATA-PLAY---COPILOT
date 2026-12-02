"""Part D (Task 2): Prompt design and few-shot ticket classification using LangChain LCEL."""
from __future__ import annotations

import json
import os
import sys
import pandas as pd
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

sys.path.insert(0, os.getcwd())
import llm_client
import mock_llm


TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
EXAMPLES_PATH = os.path.join("data", "raw", "few_shot_examples.csv")
OUT_CLASSIFICATION = os.path.join("outputs", "ticket_classification.csv")
OUT_METRICS = os.path.join("outputs", "part_d_metrics.json")
OUT_README_D = os.path.join("outputs", "readme_d.md")

ALLOWED_LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}
CLASS_SECTION_HEADER = "### 2. Ticket Classification (Weak vs Zero-Shot vs Few-Shot)"


def load_readable_tickets(
    tickets_path: str = TICKETS_PATH,
    examples_path: str = EXAMPLES_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load tickets excluding the unreadable '...' rows and load few-shot examples."""
    tickets = pd.read_csv(tickets_path)
    readable = tickets.loc[tickets["text"].astype(str).str.strip() != "..."].copy().reset_index(drop=True)
    examples = pd.read_csv(examples_path)
    return readable, examples


def invoke_llm_from_prompt(prompt_value) -> str:
    """Convert a LangChain PromptValue into role/content dicts and call call_llm."""
    msgs = [
        {"role": ROLE_MAP.get(m.type, m.type), "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return llm_client.call_llm(msgs)


def build_classifier_chain(system_prompt_text: str):
    """Build prompt | invoke_llm_from_prompt | StrOutputParser() with plain-string system message."""
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=system_prompt_text),
            ("human", "{ticket_text}"),
        ]
    )
    return prompt | invoke_llm_from_prompt | StrOutputParser()


def build_prompts(examples_df: pd.DataFrame) -> dict[str, str]:
    """Construct weak, strong zero-shot, and few-shot system prompts as plain strings."""
    weak = "TICKET CLASSIFIER. Classify the ticket."
    zero_shot = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the customer ticket into exactly one of the four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create new labels."
    )
    examples_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples_df.iterrows()
    )
    few_shot = f"{zero_shot}\n\nExamples:\n{examples_block}"
    return {"weak": weak, "zero_shot": zero_shot, "few_shot": few_shot}


def evaluate_prompt(chain, tickets_df: pd.DataFrame) -> tuple[list[str], dict]:
    """Reset mock_llm, classify all readable tickets, and record valid count, accuracy, and 429s."""
    mock_llm.reset()
    llm_client.reset_stats()

    preds = []
    for text in tickets_df["text"]:
        preds.append(chain.invoke({"ticket_text": text}).strip())

    stats = llm_client.get_stats()
    valid_count = sum(1 for p in preds if p in ALLOWED_LABELS)
    correct_count = sum(
        1 for p, truth in zip(preds, tickets_df["true_category"]) if p == truth
    )
    accuracy_pct = round(100.0 * correct_count / len(tickets_df), 2)
    return preds, {
        "n_tickets": int(len(tickets_df)),
        "valid_labels": int(valid_count),
        "correct": int(correct_count),
        "accuracy_pct": float(accuracy_pct),
        "rate_limits_recovered": int(stats["rate_limit_retries"]),
        "total_posts": int(stats["total_posts"]),
    }


def run_classification() -> dict:
    """Run weak, zero-shot, and few-shot classifiers, write CSV, and return evaluation summary."""
    readable, examples = load_readable_tickets()
    prompts = build_prompts(examples)

    preds_by_prompt = {}
    metrics_by_prompt = {}
    for name in ("weak", "zero_shot", "few_shot"):
        chain = build_classifier_chain(prompts[name])
        preds, m = evaluate_prompt(chain, readable)
        preds_by_prompt[name] = preds
        metrics_by_prompt[name] = m

    out_df = pd.DataFrame(
        {
            "ticket_id": readable["ticket_id"].values,
            "true_category": readable["true_category"].values,
            "zero_shot": preds_by_prompt["zero_shot"],
            "few_shot": preds_by_prompt["few_shot"],
        }
    )
    os.makedirs(os.path.dirname(OUT_CLASSIFICATION), exist_ok=True)
    out_df.to_csv(OUT_CLASSIFICATION, index=False)

    errors_mask = out_df["few_shot"] != out_df["true_category"]
    errors_df = readable.loc[errors_mask, ["ticket_id", "true_category", "text"]].copy()
    errors_df["zero_shot"] = out_df.loc[errors_mask, "zero_shot"].values
    errors_df["few_shot"] = out_df.loc[errors_mask, "few_shot"].values
    errors = errors_df.to_dict(orient="records")

    return {
        "metrics": metrics_by_prompt,
        "errors": errors,
        "n_output_rows": int(len(out_df)),
    }


def update_outputs(res: dict) -> None:
    """Update outputs/part_d_metrics.json and outputs/readme_d.md with Task 2 classification tables."""
    os.makedirs("outputs", exist_ok=True)
    metrics = {}
    if os.path.exists(OUT_METRICS):
        with open(OUT_METRICS, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    metrics["task2_classification"] = res
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    existing = ""
    if os.path.exists(OUT_README_D):
        with open(OUT_README_D, "r", encoding="utf-8") as f:
            existing = f.read()
        if CLASS_SECTION_HEADER in existing:
            existing = existing.split(CLASS_SECTION_HEADER)[0].rstrip() + "\n\n"
        elif existing and not existing.endswith("\n\n"):
            existing = existing.rstrip() + "\n\n"

    lines = [
        CLASS_SECTION_HEADER,
        "",
        "| Prompt | Readable Tickets | Valid Labels | Correct | Accuracy | 429s Recovered |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pname in ("weak", "zero_shot", "few_shot"):
        m = res["metrics"][pname]
        lines.append(
            f"| `{pname}` | {m['n_tickets']} | {m['valid_labels']} | {m['correct']} | {m['accuracy_pct']:.2f}% | {m['rate_limits_recovered']} |"
        )

    lines.extend(
        [
            "",
            "#### Few-Shot Misclassified Tickets",
            "",
            "| Ticket ID | True Category | Zero-Shot | Few-Shot | Text |",
            "|---|---|---|---|---|",
        ]
    )
    for err in res["errors"]:
        safe_txt = err["text"].replace("|", "\\|")
        lines.append(
            f"| {err['ticket_id']} | {err['true_category']} | {err['zero_shot']} | {err['few_shot']} | {safe_txt} |"
        )
    lines.append("")

    with open(OUT_README_D, "w", encoding="utf-8") as f:
        f.write(existing + "\n".join(lines))


def print_stage1_report_and_checks(cls_res: dict) -> None:
    """Print Task 2 classification results, the 4 few-shot errors, and Stage 1 CHECK table."""
    with open(OUT_METRICS, "r", encoding="utf-8") as f:
        all_m = json.load(f)
    demo = all_m["task1_client"]
    cm = cls_res["metrics"]

    print("\n=== Task 2: Ticket Classification (146 Readable Tickets) ===")
    for pname in ("weak", "zero_shot", "few_shot"):
        m = cm[pname]
        print(
            f"  {pname:<10} | valid={m['valid_labels']}/{m['n_tickets']} | "
            f"correct={m['correct']}/{m['n_tickets']} ({m['accuracy_pct']:.2f}%) | "
            f"429_recovered={m['rate_limits_recovered']} | posts={m['total_posts']}"
        )

    print("\n=== Few-Shot Errors (4 Tickets) ===")
    for err in cls_res["errors"]:
        print(
            f"  {err['ticket_id']} | true={err['true_category']:<12} | "
            f"zero={err['zero_shot']:<12} | few={err['few_shot']:<12} | {err['text']}"
        )

    checks = [
        ("demo_401_status", demo["status_401"], 401),
        ("demo_404_status", demo["status_404"], 404),
        ("demo_max3_finish_reason", demo["max_tokens_3_finish_reason"], "length"),
        ("demo_memory_alone", demo["memory_alone"], "I do not know your name."),
        ("demo_memory_history", demo["memory_with_history"], "Your name is Asha."),
        ("demo_30call_rate_limits", demo["loop_rate_limits_recovered"], 3),
        ("demo_30call_total_posts", demo["loop_total_posts"], 33),
        ("cls_weak_valid", cm["weak"]["valid_labels"], 0),
        ("cls_zero_valid", cm["zero_shot"]["valid_labels"], 146),
        ("cls_zero_correct", cm["zero_shot"]["correct"], 123),
        ("cls_zero_429_recovered", cm["zero_shot"]["rate_limits_recovered"], 18),
        ("cls_few_valid", cm["few_shot"]["valid_labels"], 146),
        ("cls_few_correct", cm["few_shot"]["correct"], 142),
        ("cls_few_429_recovered", cm["few_shot"]["rate_limits_recovered"], 18),
    ]

    print("\nCHECK TABLE (Part D — Stage 1)")
    print(f"{'Check':<26} | {'My Value':<30} | {'Reference':<30} | {'Status'}")
    print("-" * 96)
    fails = 0
    for name, val, ref in checks:
        ok = val == ref
        if not ok:
            fails += 1
        print(f"{name:<26} | {str(val):<30} | {str(ref):<30} | {'PASS' if ok else 'FAIL'}")
    print(f"\nStage 1 Summary: {len(checks) - fails}/{len(checks)} checks PASSED.")


def main() -> None:
    """Run Task 2 ticket classification and update metrics, CSV, and readme_d.md."""
    res = run_classification()
    update_outputs(res)
    print_stage1_report_and_checks(res)


if __name__ == "__main__":
    main()
