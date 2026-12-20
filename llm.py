"""Provider layer: single-request model communication via OpenAI-compatible APIs."""

import json
import os
import time

from groq import Groq
from openai import OpenAI

from config import DEBUG_TOKEN_USAGE, MAX_COMPLETION_TOKENS, PROVIDER_DEFAULT_URLS
from runtime import get_settings


def create_client():
    """Create the client for the currently selected provider.

    - groq: native Groq SDK (reads GROQ_API_KEY from the environment).
    - openrouter / any OpenAI-compatible transport: OpenAI SDK pointed at the
      provider base URL with the configured API key.

    Reads runtime settings on each call, so a /provider switch takes effect
    the next time a client is created.
    """
    settings = get_settings()
    provider = settings.provider

    if provider == "groq":
        return Groq()

    base_url = settings.base_url or PROVIDER_DEFAULT_URLS.get(provider)
    if not base_url:
        raise ValueError(f"Unknown provider '{provider}' and no PROVIDER_BASE_URL set")

    api_key = (
        settings.api_key
        or os.getenv("OPENROUTER_API_KEY", "")
        or os.getenv("PROVIDER_KEY", "")
    )
    if not api_key:
        raise ValueError(
            f"Provider '{provider}' needs PROVIDER_API_KEY (or OPENROUTER_API_KEY) in the environment"
        )

    headers = {}
    if provider == "openrouter":
        # OpenRouter attribution headers (optional but recommended by them).
        headers = {"X-Title": "Boreas"}

    return OpenAI(base_url=base_url, api_key=api_key, default_headers=headers)


def list_models(client) -> list[str]:
    """Return the model ids the current provider exposes, sorted.

    Works for both SDKs: Groq and OpenAI-compatible clients expose
    ``client.models.list()`` returning objects with an ``id``.
    """
    response = client.models.list()
    items = getattr(response, "data", response)
    ids: list[str] = []
    for item in items:
        model_id = getattr(item, "id", None)
        if model_id is None and isinstance(item, dict):
            model_id = item.get("id")
        if model_id:
            ids.append(model_id)
    return sorted(ids)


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


def call_llm(messages, client, tools, tool_choice="auto", model=None):
    """Send one chat-completion request and return its assistant message.

    `model` overrides the runtime-selected model for this call only (used by
    the compaction summarizer). Conversation state, tool dispatch, and
    follow-up calls belong to agent.py.
    """
    settings = get_settings()
    selected_model = model or settings.model
    if DEBUG_TOKEN_USAGE:
        serialized_messages = json.dumps(messages, ensure_ascii=False, default=str)
        serialized_tools = json.dumps(tools, ensure_ascii=False, default=str)
        print(
            f"[token-debug] {settings.provider}/{selected_model} request: "
            f"{len(messages)} messages, "
            f"{len(serialized_messages):,} message chars "
            f"(~{(len(serialized_messages) + 3) // 4:,} tokens), "
            f"{len(serialized_tools):,} tool-schema chars "
            f"(~{(len(serialized_tools) + 3) // 4:,} tokens)"
        )

    started = time.perf_counter()
    try:
        request_kwargs = {
            "model": selected_model,
            "messages": _sanitize_messages(messages),
        }
        if tools is not None:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = tool_choice
        if MAX_COMPLETION_TOKENS is not None:
            request_kwargs["max_completion_tokens"] = MAX_COMPLETION_TOKENS
        response = client.chat.completions.create(**request_kwargs)
    except Exception as error:
        if DEBUG_TOKEN_USAGE:
            print(
                f"[token-debug] {settings.provider} request failed after "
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
                f"served={getattr(response, 'model', 'n/a')}, "
                f"prompt={getattr(usage, 'prompt_tokens', 'n/a')}, "
                f"completion={getattr(usage, 'completion_tokens', 'n/a')}, "
                f"reasoning={getattr(completion_details, 'reasoning_tokens', 'n/a')}, "
                f"cached_input={getattr(prompt_details, 'cached_tokens', 'n/a')}; "
                f"latency={elapsed:.2f}s"
            )

    return response.choices[0].message
