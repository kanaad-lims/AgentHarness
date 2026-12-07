"""Interactive model picker: arrow keys + Enter, rendered inline.

prompt_toolkit is already the CLI's input layer, so the picker is a small
inline Application rather than a new dependency. When the terminal is not
interactive (piped input, tests), select_model returns None and the caller
can fall back to printing a plain numbered list.
"""

from __future__ import annotations

import sys

from prompt_toolkit import Application
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style

PICKER_WINDOW = 12

STYLE = Style.from_dict(
    {
        "current": "ansiyellow bold",
        "selected": "reverse",
        "dim": "#888888",
    }
)


def visible_range(index: int, total: int, size: int = PICKER_WINDOW) -> tuple[int, int]:
    """Return the [start, end) slice of the list to show around `index`."""
    if total <= size:
        return 0, total
    start = max(0, index - size // 2)
    start = min(start, total - size)
    return start, start + size


def select_model(models: list[str], current: str = "") -> str | None:
    """Pick a model with ↑/↓ and Enter. Returns the id, or None if cancelled."""
    if not models or not sys.stdin.isatty():
        return None

    state = {"index": models.index(current) if current in models else 0}
    result = {"value": None}

    def render() -> FormattedText:
        start, end = visible_range(state["index"], len(models))
        lines = []
        if start > 0:
            lines.append(("class:dim", f"  … {start} more above\n"))
        for position in range(start, end):
            model = models[position]
            is_selected = position == state["index"]
            pointer = "❯ " if is_selected else "  "
            if model == current:
                lines.append(("class:current", f"{pointer}{model}  ← current\n"))
            elif is_selected:
                lines.append(("class:selected", f"{pointer}{model}\n"))
            else:
                lines.append(("", f"{pointer}{model}\n"))
        if end < len(models):
            lines.append(("class:dim", f"  … {len(models) - end} more below\n"))
        lines.append(("class:dim", "↑/↓ move · Enter select · Esc cancel"))
        return FormattedText(lines)

    bindings = KeyBindings()

    @bindings.add("up")
    @bindings.add("k")
    def _up(event) -> None:
        state["index"] = max(0, state["index"] - 1)

    @bindings.add("down")
    @bindings.add("j")
    def _down(event) -> None:
        state["index"] = min(len(models) - 1, state["index"] + 1)

    @bindings.add("pageup")
    def _page_up(event) -> None:
        state["index"] = max(0, state["index"] - PICKER_WINDOW)

    @bindings.add("pagedown")
    def _page_down(event) -> None:
        state["index"] = min(len(models) - 1, state["index"] + PICKER_WINDOW)

    @bindings.add("home")
    def _home(event) -> None:
        state["index"] = 0

    @bindings.add("end")
    def _end(event) -> None:
        state["index"] = len(models) - 1

    @bindings.add("enter")
    def _accept(event) -> None:
        result["value"] = models[state["index"]]
        event.app.exit()

    @bindings.add("escape")
    @bindings.add("c-c")
    def _cancel(event) -> None:
        event.app.exit()

    app = Application(
        layout=Layout(Window(FormattedTextControl(render), dont_extend_height=True)),
        key_bindings=bindings,
        style=STYLE,
        full_screen=False,
    )
    app.run()
    return result["value"]
