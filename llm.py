"""Provider layer: single-request model communication via OpenAI-compatible APIs."""

import json
import os
import time

from groq import Groq
from openai import OpenAI

from config import (
    DEBUG_TOKEN_USAGE,
    MAX_COMPLETION_TOKENS,
    MODEL,
    PROVIDER,
    PROVIDER_API_KEY,
    PROVIDER_BASE_URL,
    PROVIDER_DEFAULT_URLS,
)


def create_client():
    """Create the client for the configured provider.

    - groq: native Groq SDK (reads GROQ_API_KEY from the environment).
    - openrouter / any OpenAI-compatible transport: OpenAI SDK pointed at the
      provider base URL with PROVIDER_API_KEY (or the provider's own env var).
    """
    if PROVIDER == "groq":
        return Groq()

    base_url = PROVIDER_BASE_URL or PROVIDER_DEFAULT_URLS.get(PROVIDER)
    if not base_url:
        raise ValueError(f"Unknown provider '{PROVIDER}' and no PROVIDER_BASE_URL set")

    api_key = (
        PROVIDER_API_KEY
        or os.getenv("OPENROUTER_API_KEY", "")
        or os.getenv("PROVIDER_KEY", "")
    )
    if not api_key:
        raise ValueError(
            f"Provider '{PROVIDER}' needs PROVIDER_API_KEY (or OPENROUTER_API_KEY) in the environment"
        )

    headers = {}
    if PROVIDER == "openrouter":
        # OpenRouter attribution headers (optional but recommended by them).
        headers = {"X-Title": "Boreas"}

    return OpenAI(base_url=base_url, api_key=api_key, default_headers=headers)


def _sanitize_messages(messages):
    """Strip provider-specific fields from message dicts before sending.

    Assistant messages dumped from one provider's response (e.g. OpenRouter's
    'reasoning_details') must not be replayed to another provider's API —
    Groq rejects unknown assistant fields with a 400. Keeping only the
    universal OpenAI dialect fields makes sessions transport-portable:
    the same checkpointed history can be sent through any provider.
    """
    allowed = {"role", "content", "tool_calls", "tool_call_id", "name"}
    sanitized = []
    for message in messages:
        if isinstance(message, dict):
            sanitized.append({k: v for k, v in message.items() if k in allowed})
        else:
            sanitized.append(message)
    return sanitized


def call_llm(messages, client, tools, tool_choice="auto"):
    """Send one chat-completion request and return its assistant message.

    Conversation state, tool dispatch, and follow-up calls belong to agent.py.
    """
    if DEBUG_TOKEN_USAGE:
        serialized_messages = json.dumps(messages, ensure_ascii=False, default=str)
        serialized_tools = json.dumps(tools, ensure_ascii=False, default=str)
        print(
            f"[token-debug] request: {len(messages)} messages, "
            f"{len(serialized_messages):,} message chars "
            f"(~{(len(serialized_messages) + 3) // 4:,} tokens), "
            f"{len(serialized_tools):,} tool-schema chars "
            f"(~{(len(serialized_tools) + 3) // 4:,} tokens)"
        )

    started = time.perf_counter()
    try:
        request_kwargs = {
            "model": MODEL,
            "messages": _sanitize_messages(messages),
            "tools": tools,
            "tool_choice": tool_choice,
        }
        if MAX_COMPLETION_TOKENS is not None:
            request_kwargs["max_completion_tokens"] = MAX_COMPLETION_TOKENS
        response = client.chat.completions.create(**request_kwargs)
    except Exception as error:
        if DEBUG_TOKEN_USAGE:
            print(
                f"[token-debug] {PROVIDER} request failed after "
                f"{time.perf_counter() - started:.2f}s: "
                f"{type(error).__name__}: {error}"
            )
        raise

    elapsed = time.perf_counter() - started
    if DEBUG_TOKEN_USAGE:
        usage = getattr(response, "usage", None)
        if usage is None:
            print(f"[token-debug] response usage unavailable ({elapsed:.2f}s)")
        else:
            completion_details = getattr(usage, "completion_tokens_details", None)
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            print(
                "[token-debug] actual usage: "
                f"prompt={getattr(usage, 'prompt_tokens', 'n/a')}, "
                f"completion={getattr(usage, 'completion_tokens', 'n/a')}, "
                f"reasoning={getattr(completion_details, 'reasoning_tokens', 'n/a')}, "
                f"cached_input={getattr(prompt_details, 'cached_tokens', 'n/a')}; "
                f"latency={elapsed:.2f}s"
            )

    return response.choices[0].message
