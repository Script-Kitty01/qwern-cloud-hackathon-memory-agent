"""Abstract base for all LLM providers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ProviderResponse:
    """Unified response from any provider."""
    text: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    cost_usd: float = 0.0


class ProviderClient(ABC):
    """Base class for all LLM provider clients."""

    def __init__(self, **kwargs) -> None:
        self.name: str = kwargs.get("name", "unknown")
        self.api_key: str = kwargs.get("api_key", "")
        self.base_url: str = kwargs.get("base_url", "")
        self.models: list[str] = kwargs.get("models", [])
        self.cost_per_1m_input: float = kwargs.get("cost_per_1m_input", 0.0)
        self.cost_per_1m_output: float = kwargs.get("cost_per_1m_output", 0.0)

    @abstractmethod
    async def complete(
        self,
        model: str,
        system: str = "",
        user: str = "",
        messages: list[dict[str, str]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> ProviderResponse:
        """Send a completion request and return a unified response.

        If `messages` is provided, it is used directly as the full message list.
        Otherwise, a simple [system, user] pair is constructed from `system` and `user`.
        """
        ...

    def _timed(self) -> float:
        return time.perf_counter()

    def _elapsed_ms(self, start: float) -> float:
        return (time.perf_counter() - start) * 1000

    def _compute_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (prompt_tokens / 1_000_000) * self.cost_per_1m_input
            + (completion_tokens / 1_000_000) * self.cost_per_1m_output
        )
