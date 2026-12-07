"""Prompt completion: slash commands and session ids after /session switch."""

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

import persistence
from cli.prompt import COMMANDS, BoreasCompleter


def _completions(text: str) -> list[str]:
    completer = BoreasCompleter(COMMANDS)
    document = Document(text, cursor_position=len(text))
    return [completion.text for completion in completer.get_completions(document, CompleteEvent())]


def test_completes_slash_commands():
    assert "/provider" in _completions("/prov")


def test_completes_session_ids_after_switch(monkeypatch):
    monkeypatch.setattr(
        persistence,
        "list_sessions",
        lambda: [{"session_id": "abc12345"}, {"session_id": "def67890"}],
    )

    assert _completions("/session switch ab") == ["abc12345"]
    assert _completions("/session switch ") == ["abc12345", "def67890"]


def test_no_session_completion_after_the_id(monkeypatch):
    monkeypatch.setattr(persistence, "list_sessions", lambda: [{"session_id": "abc12345"}])

    assert _completions("/session switch abc12345 extra") == []
