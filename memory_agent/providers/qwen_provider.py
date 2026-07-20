"""Qwen Cloud provider via DashScope OpenAI-compatible API.

Base URL: https://dashscope-intl.aliyuncs.com/compatible-mode/v1
Models: qwen-max, qwen-plus, qwen-turbo, qwen2.5-72b/32b/7b-instruct
"""

from __future__ import annotations

from .base import ProviderClient, ProviderResponse


class QwenProvider(ProviderClient):
    """Qwen Cloud via DashScope (OpenAI-compatible)."""

    def __init__(self, **kwargs) -> None:
        from openai import AsyncOpenAI
        super().__init__(**kwargs)
        self._client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url or "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            timeout=120.0,
            max_retries=1,
        )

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
        start = self._timed()

        if messages is not None:
            # Use the full context messages directly (includes memory, turns, etc.)
            pass
        else:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": user})

        kwargs = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stop:
            kwargs["stop"] = stop

        resp = await self._client.chat.completions.create(**kwargs)

        usage = resp.usage
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()

        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else 0

        return ProviderResponse(
            text=text,
            model=model,
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=self._elapsed_ms(start),
            finish_reason=choice.finish_reason or "stop",
            cost_usd=self._compute_cost(prompt_tokens, completion_tokens),
        )
