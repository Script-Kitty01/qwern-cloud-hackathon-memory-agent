"""Semantic cache using sentence-transformers embeddings.

Caches LLM responses keyed by semantic similarity of prompts.
When a new prompt is > similarity_threshold close to a cached one,
the cached response is returned instead of calling the LLM.
"""

from __future__ import annotations

import time
from typing import Optional


class SemanticCache:
    """Cosine-similarity based response cache."""

    def __init__(
        self,
        enabled: bool = True,
        ttl_seconds: int = 3600,
        similarity_threshold: float = 0.92,
    ) -> None:
        self.enabled = enabled
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self._model = None
        self._entries: dict[str, tuple[list[float], str, float]] = {}  # embedding -> (response, timestamp)

    def _ensure_model(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            self.enabled = False

    def _encode(self, text: str) -> Optional[list[float]]:
        self._ensure_model()
        if self._model is None:
            return None
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def get(self, prompt: str) -> Optional[str]:
        """Return cached response if a similar prompt exists."""
        if not self.enabled:
            return None

        embedding = self._encode(prompt)
        if embedding is None:
            return None

        now = time.time()
        best_sim = 0.0
        best_response = None

        expired = []
        for key, (cached_emb, response, ts) in self._entries.items():
            if now - ts > self.ttl_seconds:
                expired.append(key)
                continue
            sim = self._cosine_similarity(embedding, cached_emb)
            if sim > best_sim and sim >= self.similarity_threshold:
                best_sim = sim
                best_response = response

        for key in expired:
            del self._entries[key]

        return best_response

    def set(self, prompt: str, response: str) -> None:
        """Cache a response for a prompt."""
        if not self.enabled:
            return

        embedding = self._encode(prompt)
        if embedding is None:
            return

        self._entries[prompt] = (embedding, response, time.time())

    def clear(self) -> None:
        self._entries.clear()
