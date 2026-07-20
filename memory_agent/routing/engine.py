"""Routing engine — decides which model to use and executes with fallback."""

from __future__ import annotations

from typing import Optional

from ..providers.base import ProviderResponse
from ..providers.registry import ProviderRegistry
from .scorer import ModelScorer, RoutingContext


class RoutingEngine:
    """Selects the best model and executes with fallback chain."""

    def __init__(
        self,
        registry: ProviderRegistry,
        scorer: ModelScorer,
        fallback_enabled: bool = True,
        max_retries: int = 2,
    ) -> None:
        self._registry = registry
        self._scorer = scorer
        self.fallback_enabled = fallback_enabled
        self.max_retries = max_retries

    async def decide_and_execute(
        self,
        ctx: RoutingContext,
        system: str = "",
        user: str = "",
        messages: list[dict[str, str]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> tuple[ProviderResponse, list[ModelScore]]:
        """Score all models, try best first, fallback on failure.

        If `messages` is provided, it is passed directly to the provider
        (includes full memory context, turns, etc.).
        """
        rankings = self._scorer.score_all(ctx)

        if not rankings:
            raise RuntimeError("No available models for routing")

        last_error = None
        tried = 0

        for rank in rankings:
            if tried >= self.max_retries + 1:
                break

            provider = self._registry.provider_for_model(rank.model)
            if provider is None:
                continue

            try:
                tried += 1
                resp = await provider.complete(
                    model=rank.model,
                    system=system,
                    user=user,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return resp, rankings
            except Exception as e:
                last_error = e
                if not self.fallback_enabled:
                    raise
                continue

        raise RuntimeError(
            f"All models failed after {tried} attempts. "
            f"Last error: {last_error}"
        )
