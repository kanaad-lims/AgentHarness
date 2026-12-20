"""cli/ui.py — rich-based terminal presentation for the harness."""
from rich.console import Console
from rich.panel import Panel
from rich.status import Status
from rich.text import Text

from cli.art import EMBLEM

APP_NAME = "BOREAS-AGENT"
APP_VERSION = "v0.1.0"
ACCENT = "#2BD97C"
DIM = "#5E9C7B"

BANNER = r"""
██████╗  ██████╗ ██████╗ ███████╗ █████╗ ███████╗       █████╗  ██████╗ ███████╗███╗   ██╗████████╗
██╔══██╗██╔═══██╗██╔══██╗██╔════╝██╔══██╗██╔════╝      ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝
██████╔╝██║   ██║██████╔╝█████╗  ███████║███████╗█████╗███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║   
██╔══██╗██║   ██║██╔══██╗██╔══╝  ██╔══██║╚════██║╚════╝██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║   
██████╔╝╚██████╔╝██║  ██║███████╗██║  ██║███████║      ██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║   
╚═════╝  ╚═════╝ ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚══════╝      ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝   
                                                                                                   
                                                                                                     
                                                                                                  
""".strip("\n")


BANNER_GRADIENT = [
    "#D2FAD8",
    "#9BF2B4",
    "#54DE8B",
    "#1FBD66",
    "#0B7A43",
]


# Placeholder skill listing until the skills layer lands.
PLACEHOLDER_SKILLS = {
    "research": ["arxiv", "web-research"],
    "software-development": ["code-review", "debugging"],
    "productivity": ["task-planning"],
}


MAX_ROW_NAMES = 4


def _group_rows(groups: dict[str, list[str]]) -> list[str]:
    rows = []
    for group, names in sorted(groups.items()):
        shown = names[:MAX_ROW_NAMES]
        extra = len(names) - len(shown)
        row = f"[dim]{group}[/]:  " + ", ".join(shown)
        if extra > 0:
            row += f"  [dim]+{extra} more[/]"
        rows.append(row)
    return rows


def render_splash(
    console: Console,
    tool_groups: dict[str, list[str]],
    skills: dict[str, list[str]] | None = None,
    *,
    model: str = "",
    session_id: str = "",
    working_dir: str = "",
) -> None:
    """Hermes-style splash: full-width banner, titled panel, emblem left."""
    import os

    skills = skills if skills is not None else PLACEHOLDER_SKILLS
    tool_count = sum(len(names) for names in tool_groups.values())
    skill_count = sum(len(names) for names in skills.values())
    working_dir = working_dir or os.getcwd()

    console.print()

    # --- Width-proof layout ---
    emblem_lines = EMBLEM.splitlines()
    banner_lines = BANNER.splitlines()
    # rich.Columns silently stacks the blocks when the terminal is a few
    # columns too narrow, which made the splash layout flip-flop with window
    # size. Composing a single Text with a PINNED emblem column width keeps
    # the layout identical at any terminal width (clips instead of reflowing).
    left_rows: list[Text] = []
    for index, line in enumerate(emblem_lines):
        left_rows.append(Text(line, style=BANNER_GRADIENT[index % len(BANNER_GRADIENT)]))
    # left_rows.append(Text("", style=ACCENT))
    # left_rows.append(Text(f"{model}  •  local runtime", style=f"bold {ACCENT}"))
    # left_rows.append(Text(working_dir, style=DIM))
    # left_rows.append(Text(f"Session: {session_id}", style=DIM))

    right_rows: list[Text] = []
    for index, line in enumerate(banner_lines):
        right_rows.append(Text(line, style=f"bold {BANNER_GRADIENT[index % len(BANNER_GRADIENT)]}"))
    right_rows.append(Text())
    right_rows.append(Text())
    right_rows.append(Text(f"{APP_NAME} {APP_VERSION}", style=f"bold {ACCENT}"))
    right_rows.append(Text())
    right_rows.append(Text("Available Tool Groups", style=f"bold {ACCENT}"))
    for row in _group_rows(tool_groups):
        right_rows.append(Text.from_markup(row))
    right_rows.append(Text())
    right_rows.append(Text("Available Skills", style=f"bold {ACCENT}"))
    for row in _group_rows(skills):
        right_rows.append(Text.from_markup(row))
    right_rows.append(
        Text(
            f"\n{tool_count} tools  •  {skill_count} skills  •  /help for commands",
            style=DIM,
        )
    )

    emblem_width = max(len(row.plain) for row in left_rows) + 3
    combined = Text(no_wrap=True)
    for index in range(max(len(left_rows), len(right_rows))):
        left_row = left_rows[index] if index < len(left_rows) else Text()
        right_row = right_rows[index] if index < len(right_rows) else Text()
        combined.append_text(left_row)
        combined.append(" " * max(emblem_width - len(left_row.plain), 0))
        combined.append_text(right_row)
        combined.append("\n")

    title = f"{APP_NAME} {APP_VERSION}  •  experimental harness  •  local runtime"
    console.print(Panel(combined, title=title, border_style=ACCENT, padding=(1, 2)))


def show_welcome(console: Console) -> None:
    """Print the welcome + tip lines below the splash panel."""
    console.print(
        f"Welcome to {APP_NAME}! Type your message or /help for commands."
    )
    console.print(
        "[dim]◆ Tip: approvals, tools and runtime state are managed by the harness.[/]"
    )


def approval_card(console: Console, header: str, command: str) -> None:
    """Render a tool-approval request as a highlighted card."""
    body = Text()
    body.append(header + "\n", style=DIM)
    body.append(command, style=f"bold {ACCENT}")
    console.print(Panel(body, border_style=ACCENT, padding=(0, 1)))


def show_tool_event(console: Console, text: str) -> None:
    console.print(f"[{DIM}]{text}[/]")


def show_answer(console: Console, text: str) -> None:
    console.print(Panel(text, title="◆Boreas", border_style=ACCENT, padding=(0, 1)))


def run_with_spinner(console: Console, label: str):
    """Spinner context for model/tool runs."""
    return Status(f"[{ACCENT}]{label}...", spinner="dots")


HELP_TEXT = """[bold]Commands[/]
  /help              Show this help
  /browser <cmd>     Run a browser command directly (open <url> | search <query>)
  /tools             List registered tools
  /model             Show current model
  /models            List models available from the current provider
  /provider          Show current provider
  /provider <name>   Switch provider (groq | openrouter)
  /bye, /exit, /quit  Leave
  /session list      Lists the present sessions; shows current active session
  /session new       Start a new session
  /session switch <session ID> Switch to a specific session

"""

PHASE_LABELS = {
    "thinking": "thinking...",
    "planning": "planning...",
    "selecting": "selecting tool...",
    "compacting": "compacting context...",
    "accepted": "Completed",
}


def show_phase(console: Console, phase: str) -> None:
    """Print one agent-phase line (thinking / planning / selecting / accepted)."""
    label = PHASE_LABELS.get(phase, phase)
    if phase == "accepted":
        console.print(f"[bold green]✓ {label}[/]")
    elif phase == "thinking":
        console.print(f"[{ACCENT}]◆ {label}[/]")
    elif phase == "compacting":
        console.print(f"[bold yellow]⟳ {label}[/]")
    else:
        console.print(f"[{DIM}]  → {label}[/]")


def show_session_header(console: Console, session_id: str) -> None:
    """Print the boreas:local session status bar."""
    from datetime import datetime

    clock = datetime.now().strftime("%H:%M:%S")
    console.print(
        f"[{ACCENT}]◆ boreas:local[/]"
        f"  [dim]session {session_id}[/]"
        f"  [{ACCENT}]{clock}  •  READY[/]"
    )
    console.rule(style=DIM)
