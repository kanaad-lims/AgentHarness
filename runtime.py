"""Live provider/model settings for the running process.

config.py holds the startup defaults (read from the environment). The CLI can
change the provider and model at runtime (/provider, /model) without editing
source or restarting: this module holds the current values, and llm.py reads
them at call time so the next request uses the new selection.

Scope is the running process only: a restart returns to the .env defaults.
"""

from __future__ import annotations

from config import (
    MODEL,
    PROVIDER,
    PROVIDER_API_KEY,
    PROVIDER_BASE_URL,
    PROVIDER_DEFAULT_URLS,
)


class RuntimeSettings:
    """Mutable provider/model selection for the current process."""

    def __init__(self) -> None:
        self.provider = PROVIDER
        self.model = MODEL
        self.base_url = PROVIDER_BASE_URL
        self.api_key = PROVIDER_API_KEY

    @property
    def base_url_or_default(self) -> str:
        """Effective endpoint URL for the selected provider."""
        return self.base_url or PROVIDER_DEFAULT_URLS.get(self.provider, "")

    def set_provider(self, provider: str) -> str:
        """Switch provider for this process; returns the normalized name."""
        name = (provider or "").strip().lower()
        if name not in PROVIDER_DEFAULT_URLS:
            valid = ", ".join(sorted(PROVIDER_DEFAULT_URLS))
            raise ValueError(f"Unknown provider '{provider}'. Choose one of: {valid}.")
        self.provider = name
        # An env base-url override belongs to the startup provider; after a
        # switch, use the newly selected provider's default endpoint.
        self.base_url = ""
        return name

    def set_model(self, model: str) -> str:
        """Switch model id for this process; returns the normalized id."""
        name = (model or "").strip()
        if not name:
            raise ValueError("Model id must not be empty.")
        self.model = name
        return name


def resolve_model_choice(choice: str, available: list[str]) -> str:
    """Map a /models listing number or a raw model id to a model id.

    Numbers are 1-based indexes into the last /models listing; anything
    else is treated as a literal model id.
    """
    choice = (choice or "").strip()
    if not choice:
        raise ValueError("Model id must not be empty.")
    if choice.isdigit():
        index = int(choice)
        if not available:
            raise ValueError("No model list yet; run /models first.")
        if not 1 <= index <= len(available):
            raise ValueError(f"Model number {index} is out of range (1-{len(available)}).")
        return available[index - 1]
    return choice


_settings: RuntimeSettings | None = None


def get_settings() -> RuntimeSettings:
    """Return the process-wide runtime settings singleton."""
    global _settings
    if _settings is None:
        _settings = RuntimeSettings()
    return _settings


def reset_settings() -> None:
    """Drop the singleton so the next access re-reads the startup defaults."""
    global _settings
    _settings = None
