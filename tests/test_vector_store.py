"""Tests for the VectorMemoryStore."""

from __future__ import annotations

import time
import tempfile
from pathlib import Path

import pytest

from memory_agent.memory.vector_store import VectorMemoryStore, Memory


class TestMemory:
    """Tests for the Memory dataclass."""

    def test_decay_score_new_memory(self):
        mem = Memory(
            id="test-1",
            session_id="s1",
            content="Hello",
            role="user",
            importance=0.5,
        )
        score = mem.decay_score()
        assert 0.5 < score <= 1.0, f"Expected score > 0.5, got {score}"

    def test_decay_score_high_importance(self):
        mem = Memory(
            id="test-2",
            session_id="s1",
            content="Important fact",
            role="user",
            importance=1.0,
        )
        score = mem.decay_score()
        assert score > 0.8, f"High importance should give high score, got {score}"

    def test_decay_score_low_importance(self):
        mem = Memory(
            id="test-3",
            session_id="s1",
            content="casual chat",
            role="user",
            importance=0.1,
        )
        score = mem.decay_score()
        assert score < 0.8, f"Low importance should give lower score, got {score}"

    def test_decay_score_old_memory(self):
        mem = Memory(
            id="test-4",
            session_id="s1",
            content="Old memory",
            role="user",
            importance=0.5,
            created_at=time.time() - 86400 * 30,  # 30 days old
            last_accessed=time.time() - 86400 * 30,
        )
        score = mem.decay_score()
        assert score < 0.5, f"Old memory should decay, got {score}"

    def test_decay_score_frequently_accessed(self):
        mem = Memory(
            id="test-5",
            session_id="s1",
            content="Frequent memory",
            role="user",
            importance=0.5,
            access_count=100,
        )
        score = mem.decay_score()
        # Should be boosted by access count
        assert score > 0.5, f"Frequent access should boost score, got {score}"


class TestVectorMemoryStore:
    """Tests for the VectorMemoryStore."""

    @pytest.fixture
    def store(self):
        """Create a store with a temp DB."""
        tmpdir = tempfile.mkdtemp()
        db_path = Path(tmpdir) / "test_memory.db"
        store = VectorMemoryStore(
            db_path=str(db_path),
            max_memories=100,
            forget_threshold=0.05,
        )
        yield store
        # Clean up — close any open connections
        store._memories.clear()
        try:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:
            pass

    def test_add_memory(self, store):
        mem = store.add(
            session_id="s1",
            content="Hello, my name is Alice",
            role="user",
        )
        assert mem.id is not None
        assert mem.session_id == "s1"
        assert mem.role == "user"
        assert mem.importance > 0.5  # "my name is" triggers preference signal
        assert len(mem.tags) > 0

    def test_add_memory_with_explicit_importance(self, store):
        mem = store.add(
            session_id="s1",
            content="Just a test",
            role="user",
            importance=0.3,
        )
        assert mem.importance == 0.3

    def test_search_finds_relevant(self, store):
        store.add(session_id="s1", content="My name is Alice and I prefer short answers", role="user")
        store.add(session_id="s1", content="The weather is nice today", role="user")
        store.add(session_id="s1", content="I work at Acme Corp as an engineer", role="user")

        results = store.search("What is my name?", session_id="s1", top_k=2)
        assert len(results) > 0
        # First result should be about the name
        top_content = results[0][0].content.lower()
        assert "alice" in top_content or "name" in top_content

    def test_search_session_scoped(self, store):
        store.add(session_id="s1", content="Alice's secret", role="user")
        store.add(session_id="s2", content="Bob's secret", role="user")

        results = store.search("secret", session_id="s1", top_k=5)
        contents = [r[0].content for r in results]
        assert "Alice" in " ".join(contents)
        assert "Bob" not in " ".join(contents)

    def test_search_min_similarity(self, store):
        store.add(session_id="s1", content="Python programming language", role="user")

        results = store.search("quantum physics", session_id="s1", min_similarity=0.8)
        assert len(results) == 0  # Should be too dissimilar

    def test_get_preferences(self, store):
        store.extract_preference("s1", "I prefer short answers")
        store.extract_preference("s1", "My favorite color is blue")
        store.add(session_id="s1", content="Regular message", role="user")

        prefs = store.get_preferences("s1")
        assert len(prefs) == 2
        assert all(p.role == "preference" for p in prefs)

    def test_get_recent(self, store):
        for i in range(15):
            store.add(session_id="s1", content=f"Message {i}", role="user")
            time.sleep(0.001)  # Ensure different timestamps

        recent = store.get_recent("s1", n=5)
        assert len(recent) == 5
        # Most recent should be last
        assert "Message 14" in recent[0].content

    def test_forget_stale(self, store):
        # Lower the forget threshold so this memory gets cleaned up
        store.forget_threshold = 0.5
        # Add a very old, low-importance memory
        mem = Memory(
            id="old-1",
            session_id="s1",
            content="Old unimportant memory",
            role="user",
            importance=0.01,
            created_at=time.time() - 86400 * 365,  # 1 year old
            last_accessed=time.time() - 86400 * 365,
        )
        store._memories[mem.id] = mem

        removed = store._forget_stale()
        assert removed >= 1
        assert "old-1" not in store._memories

    def test_max_memories_enforced(self, store):
        store.max_memories = 10
        for i in range(20):
            store.add(session_id="s1", content=f"Message {i}", role="user")

        assert len(store._memories) <= 10

    def test_stats(self, store):
        store.add(session_id="s1", content="Hello", role="user")
        store.add(session_id="s2", content="Hi", role="user")
        store.extract_preference("s1", "I like pizza")

        stats = store.stats()
        assert stats["total_memories"] == 3
        assert stats["sessions"] == 2
        assert stats["preferences"] == 1
        assert 0 < stats["avg_importance"] <= 1.0

    def test_persistence(self, store):
        """Test that memories survive store recreation."""
        store.add(session_id="s1", content="Persistent memory", role="user", importance=0.9)

        # Create a new store with same DB
        store2 = VectorMemoryStore(
            db_path=str(store.db_path),
            max_memories=100,
        )
        assert len(store2._memories) >= 1
        contents = [m.content for m in store2._memories.values()]
        assert "Persistent memory" in contents

    def test_importance_estimation(self, store):
        # Preference signal
        mem1 = store.add(session_id="s1", content="I prefer short answers", role="user")
        assert mem1.importance > 0.5

        # Fact signal
        mem2 = store.add(session_id="s1", content="According to research, this is important", role="user")
        assert mem2.importance > 0.5

        # No signal
        mem3 = store.add(session_id="s1", content="ok", role="user", importance=0.5)
        assert mem3.importance == 0.5

    def test_tag_extraction(self, store):
        mem = store.add(session_id="s1", content="I prefer Python for coding tasks", role="user")
        assert "preference" in mem.tags
        assert "technical" in mem.tags

        mem2 = store.add(session_id="s1", content="What is the weather?", role="user")
        assert "question" in mem2.tags
