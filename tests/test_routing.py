"""Tests for the model routing system."""

from __future__ import annotations

import pytest

from memory_agent.routing.scorer import ModelScorer, RoutingContext, TaskCategory, ModelScore
from memory_agent.providers.registry import ProviderRegistry
from memory_agent.config import MemoryAgentConfig, ProviderConfig


# All 6 Qwen models for testing
ALL_QWEN_MODELS = [
    "qwen-max", "qwen-plus", "qwen-turbo",
    "qwen2.5-72b-instruct", "qwen2.5-32b-instruct", "qwen2.5-7b-instruct",
]


def _make_test_registry() -> ProviderRegistry:
    """Create a registry with all Qwen models for testing."""
    providers = [
        ProviderConfig(
            name="qwen",
            api_key="test-key",
            base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            models=ALL_QWEN_MODELS,
            cost_per_1m_input=2.0,
            cost_per_1m_output=6.0,
        )
    ]
    return ProviderRegistry(providers)


class TestRoutingContext:
    """Tests for RoutingContext."""

    def test_default_context(self):
        ctx = RoutingContext()
        assert ctx.category == TaskCategory.GENERAL
        assert ctx.user_priority == 0
        assert ctx.remaining_budget_usd == 100.0

    def test_custom_context(self):
        ctx = RoutingContext(
            category=TaskCategory.CODE_GEN,
            user_priority=2,
            remaining_budget_usd=10.0,
            monthly_budget_usd=100.0,
        )
        assert ctx.category == TaskCategory.CODE_GEN
        assert ctx.user_priority == 2
        assert ctx.remaining_budget_usd == 10.0


class TestModelScorer:
    """Tests for ModelScorer."""

    @pytest.fixture
    def scorer(self):
        registry = _make_test_registry()
        return ModelScorer(registry)

    def test_score_all_returns_ranked_models(self, scorer):
        ctx = RoutingContext(category=TaskCategory.GENERAL)
        rankings = scorer.score_all(ctx)

        assert len(rankings) > 0
        assert all(isinstance(s, ModelScore) for s in rankings)
        # Should be sorted by score descending
        scores = [s.total_score for s in rankings]
        assert scores == sorted(scores, reverse=True)

    def test_score_all_different_categories(self, scorer):
        coding_ctx = RoutingContext(category=TaskCategory.CODE_GEN)
        chat_ctx = RoutingContext(category=TaskCategory.GENERAL)

        coding_rankings = scorer.score_all(coding_ctx)
        chat_rankings = scorer.score_all(chat_ctx)

        coding_models = [s.model for s in coding_rankings]
        chat_models = [s.model for s in chat_rankings]

        # Both should include qwen models
        assert "qwen-max" in coding_models
        assert "qwen-max" in chat_models

    def test_score_all_respects_budget(self, scorer):
        # Low budget should favor cheaper models
        ctx_low = RoutingContext(
            category=TaskCategory.GENERAL,
            remaining_budget_usd=0.10,
            monthly_budget_usd=10.0,
        )
        ctx_high = RoutingContext(
            category=TaskCategory.GENERAL,
            remaining_budget_usd=1000.0,
            monthly_budget_usd=1000.0,
        )

        low_rankings = scorer.score_all(ctx_low)
        high_rankings = scorer.score_all(ctx_high)

        # qwen-turbo should rank higher (or equal) with low budget
        low_turbo_idx = next(i for i, s in enumerate(low_rankings) if s.model == "qwen-turbo")
        high_turbo_idx = next(i for i, s in enumerate(high_rankings) if s.model == "qwen-turbo")
        assert low_turbo_idx <= high_turbo_idx

    def test_all_models_scored(self, scorer):
        ctx = RoutingContext(category=TaskCategory.GENERAL)
        rankings = scorer.score_all(ctx)

        models = {s.model for s in rankings}
        expected = {
            "qwen-max", "qwen-plus", "qwen-turbo",
            "qwen2.5-72b-instruct", "qwen2.5-32b-instruct", "qwen2.5-7b-instruct",
        }
        assert models == expected

    def test_category_quality_weights_exist(self, scorer):
        """Verify all task categories have quality weights for all models."""
        categories = [
            TaskCategory.FACTUAL, TaskCategory.MATH, TaskCategory.SENTIMENT,
            TaskCategory.SUMMARIZATION, TaskCategory.NER, TaskCategory.CODE_DEBUG,
            TaskCategory.LOGIC, TaskCategory.CODE_GEN, TaskCategory.GENERAL,
        ]
        for cat in categories:
            ctx = RoutingContext(category=cat)
            rankings = scorer.score_all(ctx)
            assert len(rankings) == 6, f"Category {cat} should have 6 models"
            # All scores should be valid
            for s in rankings:
                assert 0.0 <= s.total_score <= 1.0, f"Invalid score {s.total_score} for {cat}"

    def test_blocked_models_excluded(self, scorer):
        ctx = RoutingContext(
            category=TaskCategory.GENERAL,
            blocked_models=["qwen-max", "qwen-plus"],
        )
        rankings = scorer.score_all(ctx)
        models = {s.model for s in rankings}
        assert "qwen-max" not in models
        assert "qwen-plus" not in models
        assert "qwen-turbo" in models
