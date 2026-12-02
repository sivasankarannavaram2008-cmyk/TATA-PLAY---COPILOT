"""Part D (Task 1): Demonstrate llm_client error handling, max_tokens truncation, memory, and 429 retry."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.getcwd())
import llm_client
import mock_llm


OUT_METRICS = os.path.join("outputs", "part_d_metrics.json")
OUT_README_D = os.path.join("outputs", "readme_d.md")


def run_demos() -> dict:
    """Run the four independent llm_client demonstrations, calling mock_llm.reset() before each."""
    # Demo (a): 401 (no Authorization header) and 404 (wrong URL), plus 400 (empty messages)
    mock_llm.reset()
    resp_401 = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json={"model": llm_client.DEFAULT_MODEL, "messages": [{"role": "user", "content": "Hello"}]},
    )
    mock_llm.reset()
    resp_404 = mock_llm.post(
        "https://openrouter.ai/api/v1/nonexistent",
        headers={"Authorization": "Bearer mock-key", "Content-Type": "application/json"},
        json={"model": llm_client.DEFAULT_MODEL, "messages": [{"role": "user", "content": "Hello"}]},
    )
    mock_llm.reset()
    llm_client.reset_stats()
    err_400_msg = ""
    try:
        llm_client.call_llm([])
    except RuntimeError as exc:
        err_400_msg = str(exc)
    err_400_posts = llm_client.get_stats()["total_posts"]

    # Demo (b): max_tokens=3 triggers finish_reason="length"
    mock_llm.reset()
    llm_client.reset_stats()
    short_reply = llm_client.call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)
    finish_reason_max3 = llm_client.get_stats()["last_finish_reason"]

    # Demo (c): stateless single-turn vs multi-turn history
    mock_llm.reset()
    llm_client.reset_stats()
    reply_no_history = llm_client.call_llm([{"role": "user", "content": "What is my name?"}])

    mock_llm.reset()
    llm_client.reset_stats()
    reply_with_history = llm_client.call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha."},
            {"role": "user", "content": "What is my name?"},
        ]
    )

    # Demo (d): 30-call loop triggering 3 rate limits across 33 total post calls
    mock_llm.reset()
    llm_client.reset_stats()
    for i in range(30):
        llm_client.call_llm([{"role": "user", "content": f"Ping {i}"}])
    loop_stats = llm_client.get_stats()

    return {
        "status_401": int(resp_401.status_code),
        "status_404": int(resp_404.status_code),
        "err_400_no_retry": ("HTTP 400" in err_400_msg) and (err_400_posts == 1),
        "max_tokens_3_reply": short_reply,
        "max_tokens_3_finish_reason": finish_reason_max3,
        "memory_alone": reply_no_history,
        "memory_with_history": reply_with_history,
        "loop_calls_completed": 30,
        "loop_rate_limits_recovered": loop_stats["rate_limit_retries"],
        "loop_total_posts": loop_stats["total_posts"],
    }


def save_stage1_demo_outputs(demo_res: dict) -> None:
    """Persist Task 1 demo results into outputs/part_d_metrics.json and outputs/readme_d.md."""
    os.makedirs("outputs", exist_ok=True)
    metrics = {}
    if os.path.exists(OUT_METRICS):
        with open(OUT_METRICS, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    metrics["task1_client"] = demo_res
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    lines = [
        "## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs",
        "",
        "### 1. Chat API Client (`llm_client.py`)",
        "",
        "Set `LLM_MODE=live` and `OPENROUTER_API_KEY` in the environment (never in code or committed files) to route `call_llm` through `requests.post` against the live endpoint instead of `mock_llm.post`.",
        "",
        "| Demonstration | Observed Result |",
        "|---|---|",
        f"| (a) Missing `Authorization` header / wrong URL | HTTP `{demo_res['status_401']}` / HTTP `{demo_res['status_404']}` (400 no-retry raised: `{demo_res['err_400_no_retry']}`) |",
        f"| (b) `max_tokens=3` truncation | `finish_reason = \"{demo_res['max_tokens_3_finish_reason']}\"` (`\"{demo_res['max_tokens_3_reply']}\"`) |",
        f"| (c) Stateless single-turn vs multi-turn | Alone: `\"{demo_res['memory_alone']}\"` / With history: `\"{demo_res['memory_with_history']}\"` |",
        f"| (d) 30-call loop rate-limit recovery | `{demo_res['loop_rate_limits_recovered']}` rate limits (429) recovered; `{demo_res['loop_total_posts']}` total `post` calls |",
        "",
    ]
    with open(OUT_README_D, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    """Execute Task 1 client demonstrations and save results."""
    demo_res = run_demos()
    save_stage1_demo_outputs(demo_res)
    print("=== Task 1: llm_client Demonstrations ===")
    for k, v in demo_res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
