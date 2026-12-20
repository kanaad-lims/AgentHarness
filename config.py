"""Single source of truth for all configuration values.

Every env read and default lives here. Policies, tools, presenters, and the
LLM layer import from this module; nothing else calls os.getenv directly.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# --- Model / provider ---
# Provider: "groq" (native SDK) or any OpenAI-compatible endpoint via "openrouter".
# PROVIDER_BASE_URL/PROVIDER_API_KEY override the per-provider defaults for
# any OpenAI-compatible transport (OpenRouter, OpenCode inference, vLLM, ...).
PROVIDER = os.getenv("BOREAS_PROVIDER", "groq")
PROVIDER_BASE_URL = os.getenv("PROVIDER_BASE_URL", "")
PROVIDER_API_KEY = os.getenv("PROVIDER_API_KEY", "")
PROVIDER_DEFAULT_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
MODEL = os.getenv("BOREAS_MODEL", os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"))
_COMPLETION_TOKENS = os.getenv("MAX_COMPLETION_TOKENS")
MAX_COMPLETION_TOKENS = int(_COMPLETION_TOKENS) if _COMPLETION_TOKENS else None
DEBUG_TOKEN_USAGE = True

# --- Summarizer (compaction) ---
# Empty = use the main model. Point at a fast small model to cut the latency
# compaction adds to the turn; the prompt still demands artifact preservation.
SUMMARIZER_MODEL = os.getenv("SUMMARIZER_MODEL", "")
SUMMARY_MAX_CHARS = int(os.getenv("SUMMARY_MAX_CHARS", "4000"))

# --- Loop caps (per user turn) ---
MAX_MODEL_CALLS_PER_TURN = 8
MAX_ARXIV_CALLS_PER_TURN = 3
MAX_WEB_CALLS_PER_TURN = 3
MAX_ARXIV_RESULTS_PER_CALL = 10
MAX_TOOL_RESULT_CHARS = 5000
MAX_SAME_CALL_ATTEMPTS = 3

# --- Permissions ---
REQUIRE_BASH_APPROVAL = True

# --- Presenter budgets ---
ARXIV_ABSTRACT_CHARS = int(os.getenv("ARXIV_ABSTRACT_CHARS", "300"))
ARXIV_FORMAT_MAX_CHARS = int(os.getenv("ARXIV_FORMAT_MAX_CHARS", "1500"))
BASH_RENDER_MAX_CHARS = int(os.getenv("BASH_RENDER_MAX_CHARS", "2000"))

# --- Bash execution ---
DEFAULT_TIMEOUT_SECONDS = 30
BASH_HEAD_CHARS = int(os.getenv("BASH_HEAD_CHARS", "8000"))
BASH_TAIL_CHARS = int(os.getenv("BASH_TAIL_CHARS", "8000"))
BASH_STDERR_TAIL_CHARS = int(os.getenv("BASH_STDERR_TAIL_CHARS", "4000"))

# --- arXiv tool ---
DEFAULT_MAX_RESULTS = 5
MAX_RESULTS_LIMIT = 10
TOOL_TIMEOUT_SECONDS = 45  # Wall-clock cap per arxiv/web call (they have no internal timeout)

# --- Web search ---
WEB_MAX_RESULTS_PER_CALL = 10
WEB_SNIPPET_CHARS = int(os.getenv("WEB_SNIPPET_CHARS", "300"))
WEB_FORMAT_MAX_CHARS = int(os.getenv("WEB_FORMAT_MAX_CHARS", "1500"))
    
# --- Skills ---
MAX_SKILL_READS_PER_TURN = 3
SKILL_BODY_MAX_CHARS = int(os.getenv("SKILL_BODY_MAX_CHARS", "2000"))

# --- Derived ---
RECURSION_LIMIT = 2 * MAX_MODEL_CALLS_PER_TURN + 10
