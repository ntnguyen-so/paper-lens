"""Shared inference provider factory for the CLI and HTTP service."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from paper_lens.operations import Settings


def provider_from_settings(settings: Settings) -> Any:
    """Construct the configured inference provider without hidden fallbacks."""
    if settings.provider == "openai":
        from paper_lens import service_provider

        return service_provider.OpenAIServiceProvider(
            settings.openai_url,
            settings.openai_key,
        )
    if settings.provider == "copilot":
        from paper_lens.answering import LazyCopilotProvider

        return LazyCopilotProvider()
    raise ValueError(f"Unsupported inference provider: {settings.provider}")
