"""Provider registry — maps provider names to client instances."""

from __future__ import annotations

from typing import Optional, Sequence, Union

from ..config import MemoryAgentConfig, ProviderConfig
from .base import ProviderClient


def _get_provider_class(name: str):
    """Lazy-import provider classes."""
    if name in ("qwen", "openai", "fireworks", "groq", "together"):
        from .qwen_provider import QwenProvider
        return QwenProvider
    raise ValueError(f"Unknown provider type: {name}")


_PROVIDER_ALIASES = {
    "qwen": "qwen",
    "openai": "qwen",
    "fireworks": "qwen",
    "groq": "qwen",
    "together": "qwen",
}


class ProviderRegistry:
    """Holds all configured provider clients and their models."""

    def __init__(self, config: Union[MemoryAgentConfig, Sequence[ProviderConfig]]) -> None:
        self._providers: dict[str, ProviderClient] = {}
        self._model_to_provider: dict[str, str] = {}
        self._configs: dict[str, ProviderConfig] = {}

        providers = config.providers if hasattr(config, 'providers') else config
        for pc in providers:
            self._configs[pc.name] = pc
            for model in pc.models:
                self._model_to_provider[model] = pc.name

    def _ensure_provider(self, name: str) -> Optional[ProviderClient]:
        """Lazily create a provider client on first access."""
        if name in self._providers:
            return self._providers[name]
        pc = self._configs.get(name)
        if pc is None:
            return None
        provider_type = _PROVIDER_ALIASES.get(pc.name.lower())
        if provider_type is None:
            return None
        cls = _get_provider_class(provider_type)
        client = cls(
            name=pc.name,
            api_key=pc.api_key,
            base_url=pc.base_url,
            models=pc.models,
            cost_per_1m_input=pc.cost_per_1m_input,
            cost_per_1m_output=pc.cost_per_1m_output,
        )
        self._providers[name] = client
        return client

    def get(self, name: str) -> Optional[ProviderClient]:
        return self._ensure_provider(name)

    def provider_for_model(self, model: str) -> Optional[ProviderClient]:
        provider_name = self._model_to_provider.get(model)
        if provider_name:
            return self._ensure_provider(provider_name)
        return None

    @property
    def all_models(self) -> list[str]:
        return list(self._model_to_provider.keys())

    def model_info(self, model: str) -> Optional[dict]:
        """Return model metadata without creating a client."""
        provider_name = self._model_to_provider.get(model)
        if provider_name is None:
            return None
        pc = self._configs.get(provider_name)
        if pc is None:
            return None
        return {
            "provider": provider_name,
            "model": model,
            "cost_per_1m_input": pc.cost_per_1m_input,
            "cost_per_1m_output": pc.cost_per_1m_output,
            "healthy": True,
        }
