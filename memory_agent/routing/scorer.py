"""Multi-factor model scoring — Qwen Cloud optimized.

Scores every available Qwen model across:
  - Cost (lower = better)
  - Expected quality (per task category)
  - Latency (estimated)
  - Availability (healthy/unhealthy)
  - Budget remaining
  - User priority tier

Qwen Cloud pricing (per 1M tokens, input/output):
  qwen-max:      $2.00 / $6.00
  qwen-plus:     $0.80 / $2.00
  qwen-turbo:    $0.30 / $0.60
  qwen2.5-72b:   $1.20 / $3.60 (approx)
  qwen2.5-32b:   $0.60 / $1.80 (approx)
  qwen2.5-7b:    $0.15 / $0.45 (approx)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from ..providers.registry import ProviderRegistry


class TaskCategory:
    FACTUAL = "factual"
    MATH = "math"
    SENTIMENT = "sentiment"
    SUMMARIZATION = "summarization"
    NER = "ner"
    CODE_DEBUG = "code_debug"
    LOGIC = "logic"
    CODE_GEN = "code_gen"
    GENERAL = "general"


# Per-category quality scores for Qwen models (0..1)
QWEN_QUALITY: dict[str, dict[str, float]] = {
    "qwen-max": {
        TaskCategory.FACTUAL: 0.91, TaskCategory.MATH: 0.89,
        TaskCategory.SENTIMENT: 0.90, TaskCategory.SUMMARIZATION: 0.92,
        TaskCategory.NER: 0.91, TaskCategory.CODE_DEBUG: 0.88,
        TaskCategory.LOGIC: 0.90, TaskCategory.CODE_GEN: 0.90,
        TaskCategory.GENERAL: 0.90,
    },
    "qwen-plus": {
        TaskCategory.FACTUAL: 0.86, TaskCategory.MATH: 0.82,
        TaskCategory.SENTIMENT: 0.85, TaskCategory.SUMMARIZATION: 0.87,
        TaskCategory.NER: 0.86, TaskCategory.CODE_DEBUG: 0.82,
        TaskCategory.LOGIC: 0.83, TaskCategory.CODE_GEN: 0.84,
        TaskCategory.GENERAL: 0.85,
    },
    "qwen-turbo": {
        TaskCategory.FACTUAL: 0.80, TaskCategory.MATH: 0.74,
        TaskCategory.SENTIMENT: 0.79, TaskCategory.SUMMARIZATION: 0.81,
        TaskCategory.NER: 0.80, TaskCategory.CODE_DEBUG: 0.74,
        TaskCategory.LOGIC: 0.75, TaskCategory.CODE_GEN: 0.76,
        TaskCategory.GENERAL: 0.78,
    },
    "qwen2.5-72b-instruct": {
        TaskCategory.FACTUAL: 0.88, TaskCategory.MATH: 0.85,
        TaskCategory.SENTIMENT: 0.87, TaskCategory.SUMMARIZATION: 0.89,
        TaskCategory.NER: 0.88, TaskCategory.CODE_DEBUG: 0.84,
        TaskCategory.LOGIC: 0.86, TaskCategory.CODE_GEN: 0.87,
        TaskCategory.GENERAL: 0.87,
    },
    "qwen2.5-32b-instruct": {
        TaskCategory.FACTUAL: 0.83, TaskCategory.MATH: 0.78,
        TaskCategory.SENTIMENT: 0.82, TaskCategory.SUMMARIZATION: 0.84,
        TaskCategory.NER: 0.83, TaskCategory.CODE_DEBUG: 0.78,
        TaskCategory.LOGIC: 0.79, TaskCategory.CODE_GEN: 0.80,
        TaskCategory.GENERAL: 0.82,
    },
    "qwen2.5-7b-instruct": {
        TaskCategory.FACTUAL: 0.76, TaskCategory.MATH: 0.68,
        TaskCategory.SENTIMENT: 0.75, TaskCategory.SUMMARIZATION: 0.77,
        TaskCategory.NER: 0.76, TaskCategory.CODE_DEBUG: 0.68,
        TaskCategory.LOGIC: 0.70, TaskCategory.CODE_GEN: 0.72,
        TaskCategory.GENERAL: 0.74,
    },
}

_DEFAULT_QUALITY = 0.75

# Estimated latency in ms for Qwen models
_QWEN_LATENCY: dict[str, float] = {
    "qwen-max": 1200,
    "qwen-plus": 600,
    "qwen-turbo": 300,
    "qwen2.5-72b-instruct": 900,
    "qwen2.5-32b-instruct": 500,
    "qwen2.5-7b-instruct": 250,
}
_DEFAULT_LATENCY = 600


@dataclass
class ModelScore:
    model: str
    provider: str
    total_score: float
    cost_score: float
    quality_score: float
    latency_score: float
    availability_score: float
    budget_score: float
    priority_score: float
    estimated_cost_usd: float
    estimated_latency_ms: float


@dataclass
class RoutingContext:
    category: str = TaskCategory.GENERAL
    user_priority: int = 0  # 0=normal, 1=high, 2=critical
    remaining_budget_usd: float = 100.0
    monthly_budget_usd: float = 100.0
    blocked_models: list[str] = field(default_factory=list)
    preferred_providers: list[str] = field(default_factory=list)


class ModelScorer:
    """Scores every available Qwen model across 6 dimensions."""

    DEFAULT_WEIGHTS = {
        "cost": 0.25,
        "quality": 0.35,
        "latency": 0.10,
        "availability": 0.15,
        "budget": 0.10,
        "priority": 0.05,
    }

    def __init__(
        self,
        registry: ProviderRegistry,
        weights: dict[str, float] | None = None,
    ) -> None:
        self._registry = registry
        self._weights = weights or dict(self.DEFAULT_WEIGHTS)

    def score_all(self, ctx: RoutingContext) -> list[ModelScore]:
        scores = []
        for model in self._registry.all_models:
            info = self._registry.model_info(model)
            if info is None:
                continue
            score = self._score_one(model, info, ctx)
            if score is not None:
                scores.append(score)
        scores.sort(key=lambda s: s.total_score, reverse=True)
        return scores

    def _score_one(
        self, model: str, info: dict, ctx: RoutingContext
    ) -> Optional[ModelScore]:
        provider_name = info["provider"]

        if model in ctx.blocked_models:
            return None

        # Availability
        availability_score = 1.0 if info.get("healthy", True) else 0.0

        # Quality (Qwen-specific)
        model_qualities = QWEN_QUALITY.get(model, {})
        quality_score = model_qualities.get(ctx.category, _DEFAULT_QUALITY)

        # Cost
        cost_input = info.get("cost_per_1m_input", 0)
        cost_output = info.get("cost_per_1m_output", 0)
        avg_cost = (cost_input + cost_output) / 2 if (cost_input + cost_output) > 0 else 0
        cost_score = 1.0 / (1.0 + math.log2(1 + avg_cost)) if avg_cost > 0 else 1.0

        estimated_cost = (500 / 1_000_000) * cost_input + (200 / 1_000_000) * cost_output

        # Latency
        est_latency = _QWEN_LATENCY.get(model, _DEFAULT_LATENCY)
        latency_score = 1.0 / (1.0 + est_latency / 500.0)

        # Budget
        budget_ratio = ctx.remaining_budget_usd / max(ctx.monthly_budget_usd, 1.0)
        budget_score = min(1.0, budget_ratio)

        # Priority
        priority_map = {0: 0.5, 1: 0.75, 2: 1.0}
        priority_score = priority_map.get(ctx.user_priority, 0.5)

        total = (
            self._weights["cost"] * cost_score
            + self._weights["quality"] * quality_score
            + self._weights["latency"] * latency_score
            + self._weights["availability"] * availability_score
            + self._weights["budget"] * budget_score
            + self._weights["priority"] * priority_score
        )

        return ModelScore(
            model=model,
            provider=provider_name,
            total_score=round(total, 4),
            cost_score=round(cost_score, 4),
            quality_score=round(quality_score, 4),
            latency_score=round(latency_score, 4),
            availability_score=round(availability_score, 4),
            budget_score=round(budget_score, 4),
            priority_score=round(priority_score, 4),
            estimated_cost_usd=round(estimated_cost, 6),
            estimated_latency_ms=est_latency,
        )
