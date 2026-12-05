from copy import deepcopy
from types import SimpleNamespace

import llm


def test_call_llm_uses_native_groq_sdk_and_returns_assistant_message(monkeypatch):
    requests = []
    response_message = SimpleNamespace(content="Hello", tool_calls=[])

    class FakeCompletions:
        def create(self, **kwargs):
            requests.append(deepcopy(kwargs))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=response_message)],
                usage=None,
            )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    monkeypatch.setattr(llm, "DEBUG_TOKEN_USAGE", False)

    result = llm.call_llm(
        [{"role": "user", "content": "Hi"}],
        client,
        tools=[{"type": "function", "function": {"name": "example"}}],
    )

    assert result is response_message
    assert requests[0]["model"] == llm.MODEL
    assert requests[0]["tools"] == [{"type": "function", "function": {"name": "example"}}]
    assert requests[0]["tool_choice"] == "auto"
    if llm.MAX_COMPLETION_TOKENS is None:
        assert "max_completion_tokens" not in requests[0]
    else:
        assert requests[0]["max_completion_tokens"] == llm.MAX_COMPLETION_TOKENS
    assert requests[0]["messages"] == [{"role": "user", "content": "Hi"}]


def test_call_llm_strips_provider_specific_fields(monkeypatch):
    """Cross-provider portability: a session built on OpenRouter stores
    assistant messages with provider-specific fields (reasoning_details).
    Replaying that history to Groq must not ship those fields — Groq 400s
    on unknown assistant message properties. The sanitizer keeps only the
    universal dialect."""
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
                usage=None,
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr(llm, "DEBUG_TOKEN_USAGE", False)
    monkeypatch.setattr(llm, "MODEL", "any-model")

    openrouter_history = [
        {"role": "system", "content": "sys"},
        {
            "role": "assistant",
            "content": "Answer",
            "reasoning_details": [{"type": "reasoning.text", "text": "secret thoughts"}],
            "reasoning": "secret",
            "provider_specific_field": {"x": 1},
        },
        {"role": "user", "content": "next question"},
    ]

    llm.call_llm(openrouter_history, client, tools=None)

    sent = captured["messages"]
    assistant = sent[1]
    assert assistant == {"role": "assistant", "content": "Answer"}
    assert "reasoning_details" not in assistant
    # The ORIGINAL history is untouched — state/checkpoint must keep full
    # fidelity; only the outbound request is normalized.
    assert "reasoning_details" in openrouter_history[1]


def test_call_llm_preserves_tool_call_fields(monkeypatch):
    """Sanitizing must keep the universal fields the tool loop depends on:
    assistant tool_calls and their id/name/arguments on tool messages."""
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
                usage=None,
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr(llm, "DEBUG_TOKEN_USAGE", False)
    monkeypatch.setattr(llm, "MODEL", "any-model")

    history = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-1", "type": "function",
                 "function": {"name": "arxiv_search", "arguments": "{\"query\": \"x\"}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "name": "arxiv_search", "content": "results"},
    ]

    llm.call_llm(history, client, tools=None)

    sent = captured["messages"]
    assert sent[0]["tool_calls"] == history[0]["tool_calls"]
    assert sent[1] == {"role": "tool", "tool_call_id": "call-1", "name": "arxiv_search", "content": "results"}


def test_create_client_uses_groq_sdk(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    created = object()
    monkeypatch.setattr(llm, "Groq", lambda: created)

    assert llm.create_client() is created


def test_create_client_uses_openai_sdk_for_openrouter(monkeypatch):
    """OpenRouter (and any OpenAI-compatible provider) goes through the OpenAI
    SDK pointed at the provider's base URL with the resolved API key."""
    created = object()

    class FakeOpenAI:
        def __init__(self, *, base_url, api_key, default_headers=None):
            assert base_url == "https://openrouter.ai/api/v1"
            assert api_key == "test-key"
            self.sentinel = created

        def __eq__(self, other):
            return isinstance(other, FakeOpenAI)

    monkeypatch.setattr(llm, "PROVIDER", "openrouter")
    monkeypatch.setattr(llm, "PROVIDER_BASE_URL", "")
    monkeypatch.setattr(llm, "PROVIDER_API_KEY", "test-key")
    monkeypatch.setattr(llm, "OpenAI", FakeOpenAI)

    client = llm.create_client()
    assert client.sentinel == created


def test_create_client_rejects_provider_without_key(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER", "openrouter")
    monkeypatch.setattr(llm, "PROVIDER_BASE_URL", "")
    monkeypatch.setattr(llm, "PROVIDER_API_KEY", "")
    monkeypatch.setattr(llm, "os", type("os_shim", (), {"getenv": staticmethod(lambda *_a, **_k: "")}))

    import pytest

    with pytest.raises(ValueError):
        llm.create_client()
