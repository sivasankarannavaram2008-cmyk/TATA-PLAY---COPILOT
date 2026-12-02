"""Reliable chat-completion client wrapping mock_llm.py with an optional LLM_MODE=live switch."""
from __future__ import annotations

import os
import time
import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

_stats = {
    "total_posts": 0,
    "rate_limit_retries": 0,
    "last_finish_reason": None,
    "length_truncated_calls": 0,
}


def reset_stats() -> None:
    """Reset local client call and retry counters for reproducible run reporting."""
    _stats["total_posts"] = 0
    _stats["rate_limit_retries"] = 0
    _stats["last_finish_reason"] = None
    _stats["length_truncated_calls"] = 0


def get_stats() -> dict:
    """Return a copy of client call, retry, and finish_reason statistics."""
    return dict(_stats)


def _select_transport() -> tuple[callable, str, str]:
    """Select mock or live HTTP transport, endpoint URL, and bearer token from environment."""
    mode = os.environ.get("LLM_MODE", "mock").strip().lower()
    if mode == "live":
        import requests

        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("LLM_MODE=live requires OPENROUTER_API_KEY to be set in the environment.")
        url = os.environ.get("LLM_URL", LIVE_URL).strip() or LIVE_URL
        return requests.post, url, api_key

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip() or "mock-key"
    return mock_llm.post, mock_llm.URL, api_key


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
) -> str:
    """Send chat messages to mock_llm (or live OpenRouter when LLM_MODE=live) with 429 retry."""
    post_fn, url, api_key = _select_transport()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        _stats["total_posts"] += 1
        resp = post_fn(url, headers=headers, json=payload, timeout=30)
        code = resp.status_code

        if code == 200:
            body = resp.json()
            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason", "stop")
            _stats["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                _stats["length_truncated_calls"] += 1
            return choice["message"]["content"]

        if code == 429:
            if attempt < MAX_RETRIES:
                _stats["rate_limit_retries"] += 1
                time.sleep(BASE_DELAY * (2**attempt))
                continue
            raise RuntimeError("HTTP 429: Rate limit exceeded after maximum retries.")

        raise RuntimeError(f"HTTP {code}: {resp.text}")

    raise RuntimeError("Unexpected termination of retry loop.")
