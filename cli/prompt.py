"""prompt_toolkit session: history, slash-command completion, styling."""

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion, WordCompleter
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.styles import Style

COMMANDS = [
    "/bye",
    "/exit",
    "/quit",
    "/help",
    "/browser",
    "/model",
    "/models",
    "/provider",
    "/tools",
    "/session new",
    "/session list",
    "/session switch",
]

STYLE = Style.from_dict(
    {
        "prompt": "bold #2BD97C",
        "completion-menu.completion": "bg:#1c1c1c #2BD97C",
        "completion-menu.completion.current": "bg:#2BD97C #000000",
    }
)

_SESSION_SWITCH = "/session switch "


class BoreasCompleter(Completer):
    """Slash-command completion, plus session ids after /session switch."""

    def __init__(self, commands: list[str]) -> None:
        self._commands = WordCompleter(commands, ignore_case=True, sentence=True)

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor.lstrip()
        if text.startswith(_SESSION_SWITCH):
            prefix = text[len(_SESSION_SWITCH):]
            if " " in prefix:
                return
            from persistence import list_sessions

            for session in list_sessions():
                session_id = session["session_id"]
                if session_id.startswith(prefix):
                    yield Completion(session_id, start_position=-len(prefix))
            return
        yield from self._commands.get_completions(document, complete_event)


def create_session(extra_commands: list[str] | None = None) -> PromptSession:
    """Build the interactive prompt session with command completion."""
    words = COMMANDS + (extra_commands or [])
    return PromptSession(
        message=[("class:prompt", "> ")],
        history=InMemoryHistory(),
        completer=BoreasCompleter(words),
        style=STYLE,
    )
