import datetime
import re
from types import SimpleNamespace

import pytest

import agent
from tools import todo_tool


def _tool_call(name, arguments, call_id="call-1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_run_turn_returns_final_model_answer(monkeypatch):
    response = SimpleNamespace(content="Hello!", tool_calls=[])
    monkeypatch.setattr(agent, "call_llm", lambda *_args: response)
    messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}, {"role": "user", "content": "Hi"}]

    answer = agent.run_turn(messages, client=object(), session_id="test-session")

    assert answer == "Hello!"
    assert messages[-1] == {"role": "assistant", "content": "Hello!"}


def test_run_turn_dispatches_tool_then_sends_result_back(monkeypatch):
    monkeypatch.setattr(todo_tool, "_TODOS", [])
    plan = [{"task": "Inspect project", "status": "in_progress"}]
    responses = iter(
        [
            SimpleNamespace(
                content=None,
                tool_calls=[
                    _tool_call(
                        "write_todos",
                        '{"todos":[{"task":"Inspect project","status":"in_progress"}]}',
                    )
                ],
                model_dump=lambda exclude_none=True: {
                    "role": "assistant",
                    "tool_calls": [{"id": "call-1", "type": "function"}],
                },
            ),
            SimpleNamespace(content="Plan saved.", tool_calls=[]),
        ]
    )
    requests = []
    monkeypatch.setattr(
        agent,
        "call_llm",
        lambda messages, client, tools: requests.append((messages, tools)) or next(responses),
    )
    messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}, {"role": "user", "content": "Plan this"}]

    answer = agent.run_turn(messages, client=object(), session_id="test-session")

    assert answer == "Plan saved."
    assert todo_tool.get_todos() == plan
    assert messages[-2]["role"] == "tool"
    assert messages[-2]["content"] == "Plan saved: 1 tasks, 1 remaining."
    assert requests[0][1] == agent.TOOL_SCHEMAS
    plan_message = next(m for m in requests[1][0] if "Current plan (authoritative)" in str(m.get("content")))
    assert plan_message["role"] == "system"


def test_run_turn_enforces_arxiv_limit_for_parallel_tool_calls(monkeypatch):
    searches = []
    monkeypatch.setattr(agent, "DEBUG_TOKEN_USAGE", False)
    monkeypatch.setattr("policies.checks.MAX_ARXIV_CALLS_PER_TURN", 3)
    monkeypatch.setitem(
        agent.TOOLS,
        "arxiv_search",
        lambda query, **_kwargs: searches.append(query) or [{"title": "Paper"}],
    )
    tool_calls = [
        _tool_call("arxiv_search", f'{{"query":"topic {index}"}}', f"id-{index}")
        for index in range(4)
    ]
    responses = iter(
        [
            SimpleNamespace(
                content=None,
                tool_calls=tool_calls,
                model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []},
            ),
            SimpleNamespace(content="Here are the papers.", tool_calls=[]),
        ]
    )
    monkeypatch.setattr(agent, "call_llm", lambda *_args: next(responses))
    messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}]

    agent.run_turn(messages, client=object(), session_id="test-session")

    assert searches == ["topic 0", "topic 1", "topic 2"]
    tool_results = [message["content"] for message in messages if message.get("role") == "tool"]
    assert any("ArXiv search limit reached" in result for result in tool_results)


def test_duplicate_tool_call_is_not_executed_twice(monkeypatch):
    calls = []
    monkeypatch.setattr(agent, "DEBUG_TOKEN_USAGE", False)
    monkeypatch.setitem(agent.TOOLS, "arxiv_search", lambda query: calls.append(query) or "results")
    duplicate_call = _tool_call("arxiv_search", '{"query":"attention"}')
    responses = iter(
        [
            SimpleNamespace(
                content=None,
                tool_calls=[duplicate_call, duplicate_call],
                model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []},
            ),
            SimpleNamespace(content="Done.", tool_calls=[]),
        ]
    )
    monkeypatch.setattr(agent, "call_llm", lambda *_args: next(responses))
    messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}]

    agent.run_turn(messages, client=object(), session_id="test-session")

    assert calls == ["attention"]
    tool_results = [message["content"] for message in messages if message.get("role") == "tool"]
    assert tool_results[1].startswith("Duplicate tool call skipped")


def test_failed_tool_call_may_retry_identical_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(agent, "DEBUG_TOKEN_USAGE", False)
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    monkeypatch.setattr("policies.checks.MAX_SAME_CALL_ATTEMPTS", 3)
    monkeypatch.setitem(
        agent.TOOLS, "bash", lambda command: calls.append(command) or "Error: boom"
    )
    failing_call = _tool_call("bash", '{"command":"pwd"}')
    responses = iter(
        [
            SimpleNamespace(
                content=None,
                tool_calls=[failing_call],
                model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []},
            ),
            SimpleNamespace(
                content=None,
                tool_calls=[failing_call],
                model_dump=lambda exclude_none=True: {"role": "assistant", "tool_calls": []},
            ),
            SimpleNamespace(content="Gave up.", tool_calls=[]),
        ]
    )
    monkeypatch.setattr(agent, "call_llm", lambda *_args: next(responses))
    messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}]

    agent.run_turn(messages, client=object(), session_id="test-session")

    assert calls == ["pwd", "pwd"]
    tool_results = [message["content"] for message in messages if message.get("role") == "tool"]
    assert all(result == "Error: boom" for result in tool_results)


def test_date_context_is_sent_per_request_but_not_persisted(monkeypatch):
    """The runtime date is injected at the tail of every request (after the
    cacheable prefix) and never written into the persisted history."""
    captured = []
    response = SimpleNamespace(content="Hello!", tool_calls=[])
    monkeypatch.setattr(
        agent,
        "call_llm",
        lambda messages, client, tools: captured.append(messages) or response,
    )
    messages = [
        {"role": "system", "content": agent.SYSTEM_PROMPT},
        {"role": "user", "content": "Hi"},
    ]

    agent.run_turn(messages, client=object(), session_id="test-session")

    date_message = captured[0][-1]
    assert date_message["role"] == "system"
    content = date_message["content"]
    assert re.fullmatch(
        r"Today is [A-Z][a-z]+, \d{2} [A-Z][a-z]+ \d{4} \(timezone: [^)]+\)\.",
        content,
    )

    now = datetime.datetime.now().astimezone()
    recent = {
        now.strftime("%A, %d %B %Y"),
        (now - datetime.timedelta(days=1)).strftime("%A, %d %B %Y"),
    }
    assert any(day in content for day in recent)

    # Per-request only: it must not leak into the working history/checkpoint.
    assert all(message.get("content") != content for message in messages)


def test_failed_turn_closes_history_and_repairs_checkpoint(monkeypatch):
    """A provider failure must not leave an unanswered user message in memory
    or a half-turn in the checkpoint: the turn is closed with a concrete
    assistant error message in both."""
    def boom(*_args):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(agent, "call_llm", boom)
    messages = [
        {"role": "system", "content": agent.SYSTEM_PROMPT},
        {"role": "user", "content": "Hi"},
    ]

    with pytest.raises(RuntimeError):
        agent.run_turn(messages, client=object(), session_id="test-session")

    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"].startswith("Request failed: RuntimeError: provider exploded")
    assert messages[-2]["role"] == "user"

    from persistence.checkpoint import load_thread_state

    saved = load_thread_state("test-session")
    assert saved is not None
    assert saved["messages"][-1]["content"] == messages[-1]["content"]


def test_failed_tool_step_answers_dangling_tool_calls(monkeypatch):
    """If a step fails after the model requested tools but before they ran,
    every dangling tool call gets a tool result and the turn is closed."""
    monkeypatch.setattr(agent, "DEBUG_TOKEN_USAGE", False)
    response = SimpleNamespace(
        content=None,
        tool_calls=[_tool_call("arxiv_search", '{"query":"x"}')],
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "tool_calls": [
                {"id": "call-1", "type": "function",
                 "function": {"name": "arxiv_search", "arguments": "{\"query\": \"x\"}"}}
            ],
        },
    )
    monkeypatch.setattr(agent, "call_llm", lambda *_args: response)

    def explode(*_args, **_kwargs):
        raise RuntimeError("policy crashed")

    monkeypatch.setattr(agent, "check_tool_call", explode)
    messages = [
        {"role": "system", "content": agent.SYSTEM_PROMPT},
        {"role": "user", "content": "find papers"},
    ]

    with pytest.raises(RuntimeError):
        agent.run_turn(messages, client=object(), session_id="test-session")

    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call-1"]
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"].startswith("Request failed: RuntimeError: policy crashed")


def test_format_arxiv_results_shortens_abstracts_and_keeps_links():
    from presenters import arxiv as arxiv_presenter

    papers = [
        {
            "title": "Full Title One",
            "authors": "A One, B Two, C Three, D Four",
            "published": "2026-10-01",
            "summary": "word " * 500,
            "url": "http://arxiv.org/abs/0001",
            "pdf_url": "",
        },
        {
            "title": "Full Title Two",
            "authors": "E Five",
            "published": "2026-10-02",
            "summary": "word " * 500,
            "url": "http://arxiv.org/abs/0002",
            "pdf_url": "",
        },
    ]

    text = arxiv_presenter.format_arxiv_results(papers)

    assert "Full Title One" in text
    assert "http://arxiv.org/abs/0001" in text
    assert "et al." in text
    assert "[truncated]" in text
    assert len(text) <= arxiv_presenter.ARXIV_FORMAT_MAX_CHARS + 100


def test_format_arxiv_single_paper_returns_full_abstract():
    from presenters import arxiv as arxiv_presenter

    paper = {
        "title": "T",
        "authors": "A",
        "published": "2026-10-01",
        "summary": "word " * 500,
        "url": "http://arxiv.org/abs/0001",
        "pdf_url": "",
    }

    text = arxiv_presenter.format_arxiv_results([paper])

    assert "full abstract" in text
    assert "[truncated]" not in text
