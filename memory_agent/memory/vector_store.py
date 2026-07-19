"""Vector-based memory store with semantic retrieval.

Uses sentence-transformers to embed memories and cosine similarity
for retrieval. Supports importance scoring, decay, and forgetting.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Memory:
    """A single memory entry with embedding and metadata."""
    id: str
    session_id: str
    content: str
    role: str  # "user" | "assistant" | "preference" | "fact"
    importance: float = 0.5  # 0..1, higher = more important
    embedding: list[float] | None = None
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    tags: list[str] = field(default_factory=list)

    def decay_score(self, now: float | None = None) -> float:
        """Compute a retrieval score combining importance, recency, and frequency.

        Uses Ebbinghaus-style forgetting curve: score decays over time
        but is boosted by importance and access frequency.
        """
        now = now or time.time()
        age_hours = (now - self.created_at) / 3600.0
        recency_hours = (now - self.last_accessed) / 3600.0

        # Importance-weighted decay (higher importance = slower decay)
        decay_rate = 0.1 * (1.0 - self.importance)
        recency_score = math.exp(-decay_rate * recency_hours)

        # Frequency boost (log scale to avoid dominance)
        freq_boost = math.log(1 + self.access_count) * 0.1

        # Combined score
        return min(1.0, self.importance * 0.5 + recency_score * 0.3 + freq_boost + 0.2)


class VectorMemoryStore:
    """Persistent vector-based memory store.

    Features:
    - Semantic search via cosine similarity on embeddings
    - Importance scoring with Ebbinghaus-style decay
    - Automatic forgetting of low-importance, stale memories
    - SQLite-backed persistence for cross-session recall
    - Preference extraction and tagging
    """

    def __init__(
        self,
        db_path: str = "data/memory_store.db",
        max_memories: int = 10000,
        forget_threshold: float = 0.1,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_memories = max_memories
        self.forget_threshold = forget_threshold
        self._model = None
        self._memories: dict[str, Memory] = {}
        self._load_from_db()

    def _ensure_model(self):
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer("all-MiniLM-L6-v2")

    def _encode(self, text: str) -> list[float]:
        self._ensure_model()
        if self._model is None:
            return [0.0] * 384  # fallback
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        if not a or not b:
            return 0.0
        return sum(x * y for x, y in zip(a, b))

    def add(
        self,
        session_id: str,
        content: str,
        role: str = "user",
        importance: float = 0.5,
        tags: list[str] | None = None,
    ) -> Memory:
        """Add a memory with automatic importance estimation."""
        import uuid

        # Auto-estimate importance from content signals
        if importance == 0.5:
            importance = self._estimate_importance(content, role)

        embedding = self._encode(content)

        mem = Memory(
            id=str(uuid.uuid4()),
            session_id=session_id,
            content=content,
            role=role,
            importance=importance,
            embedding=embedding,
            tags=tags or self._extract_tags(content),
        )

        self._memories[mem.id] = mem
        self._save_to_db(mem)

        # Trigger forgetting if over capacity
        if len(self._memories) > self.max_memories:
            self._forget_stale()

        return mem

    def search(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 5,
        min_similarity: float = 0.3,
    ) -> list[tuple[Memory, float]]:
        """Semantic search over memories. Optionally scoped to a session."""
        query_emb = self._encode(query)

        candidates = self._memories.values()
        if session_id:
            candidates = [m for m in candidates if m.session_id == session_id]

        scored = []
        now = time.time()
        for mem in candidates:
            if mem.embedding is None:
                continue
            sim = self._cosine_similarity(query_emb, mem.embedding)
            decay = mem.decay_score(now)

            # Combined score: 70% semantic + 30% decay
            combined = sim * 0.7 + decay * 0.3

            if combined >= min_similarity:
                scored.append((mem, combined))
                mem.last_accessed = now
                mem.access_count += 1

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_preferences(self, session_id: str) -> list[Memory]:
        """Retrieve user preference memories for a session."""
        return [
            m for m in self._memories.values()
            if m.session_id == session_id and m.role == "preference"
        ]

    def get_recent(self, session_id: str, n: int = 10) -> list[Memory]:
        """Get most recent memories for a session."""
        session_mems = [m for m in self._memories.values() if m.session_id == session_id]
        session_mems.sort(key=lambda m: m.created_at, reverse=True)
        return session_mems[:n]

    def extract_preference(self, session_id: str, content: str) -> Memory:
        """Extract and store a user preference from conversation."""
        return self.add(
            session_id=session_id,
            content=content,
            role="preference",
            importance=0.8,  # preferences are high importance
            tags=["preference"],
        )

    def _estimate_importance(self, content: str, role: str) -> float:
        """Heuristic importance estimation from content signals."""
        score = 0.5

        # Preferences are important
        preference_signals = [
            "i prefer", "i like", "i want", "i need", "my favorite",
            "i don't like", "i hate", "always", "never", "important",
            "remember", "don't forget", "my name is", "i am", "i work",
        ]
        for signal in preference_signals:
            if signal in content.lower():
                score += 0.1

        # Facts and knowledge are important
        fact_signals = [
            "actually", "the fact is", "it turns out", "research shows",
            "according to", "specifically", "in particular",
        ]
        for signal in fact_signals:
            if signal in content.lower():
                score += 0.05

        # Longer content tends to be more substantive
        if len(content) > 200:
            score += 0.1

        # Assistant responses with reasoning are important
        if role == "assistant" and any(w in content.lower() for w in ["because", "therefore", "however"]):
            score += 0.05

        return min(1.0, score)

    def _extract_tags(self, content: str) -> list[str]:
        """Extract simple tags from content."""
        tags = []
        lower = content.lower()

        tag_keywords = {
            "preference": ["prefer", "like", "favorite", "want", "need"],
            "personal": ["my name", "i am", "i work", "i live", "my "],
            "technical": ["code", "api", "function", "class", "bug", "error", "python", "javascript"],
            "question": ["what", "how", "why", "when", "where", "can you", "could you"],
            "task": ["todo", "task", "reminder", "deadline", "schedule"],
        }

        for tag, keywords in tag_keywords.items():
            if any(kw in lower for kw in keywords):
                tags.append(tag)

        return tags

    def _forget_stale(self) -> int:
        """Remove memories below the forget threshold. Returns count removed."""
        now = time.time()
        to_remove = []

        for mem_id, mem in self._memories.items():
            if mem.decay_score(now) < self.forget_threshold:
                to_remove.append(mem_id)

        # If still over capacity, remove lowest-scoring
        if len(self._memories) - len(to_remove) > self.max_memories:
            sorted_mems = sorted(
                self._memories.items(),
                key=lambda x: x[1].decay_score(now),
            )
            extra = len(self._memories) - self.max_memories
            for mem_id, _ in sorted_mems[:extra]:
                if mem_id not in to_remove:
                    to_remove.append(mem_id)

        for mem_id in to_remove:
            del self._memories[mem_id]

        self._delete_from_db(to_remove)
        return len(to_remove)

    # --- SQLite persistence ---

    def _load_from_db(self) -> None:
        if not self.db_path.exists():
            return
        import sqlite3
        try:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM memories WHERE decay_score > ?",
                (self.forget_threshold,),
            ).fetchall()
            for row in rows:
                mem = Memory(
                    id=row["id"],
                    session_id=row["session_id"],
                    content=row["content"],
                    role=row["role"],
                    importance=row["importance"],
                    embedding=json.loads(row["embedding"]) if row["embedding"] else None,
                    created_at=row["created_at"],
                    last_accessed=row["last_accessed"],
                    access_count=row["access_count"],
                    tags=json.loads(row["tags"]) if row["tags"] else [],
                )
                self._memories[mem.id] = mem
            conn.close()
        except Exception:
            pass

    def _save_to_db(self, mem: Memory) -> None:
        import sqlite3
        try:
            conn = sqlite3.connect(str(self.db_path))
            conn.execute(
                """CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    session_id TEXT,
                    content TEXT,
                    role TEXT,
                    importance REAL,
                    embedding TEXT,
                    created_at REAL,
                    last_accessed REAL,
                    access_count INTEGER,
                    tags TEXT,
                    decay_score REAL
                )"""
            )
            conn.execute(
                """INSERT OR REPLACE INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    mem.id, mem.session_id, mem.content, mem.role,
                    mem.importance,
                    json.dumps(mem.embedding) if mem.embedding else None,
                    mem.created_at, mem.last_accessed, mem.access_count,
                    json.dumps(mem.tags),
                    mem.decay_score(),
                ),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    def _delete_from_db(self, mem_ids: list[str]) -> None:
        if not mem_ids:
            return
        import sqlite3
        try:
            conn = sqlite3.connect(str(self.db_path))
            placeholders = ",".join("?" * len(mem_ids))
            conn.execute(
                f"DELETE FROM memories WHERE id IN ({placeholders})",
                mem_ids,
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    def stats(self) -> dict:
        """Return memory store statistics."""
        now = time.time()
        memories = list(self._memories.values())
        return {
            "total_memories": len(memories),
            "sessions": len(set(m.session_id for m in memories)),
            "avg_importance": sum(m.importance for m in memories) / max(len(memories), 1),
            "preferences": sum(1 for m in memories if m.role == "preference"),
            "oldest_hours": (now - min(m.created_at for m in memories)) / 3600 if memories else 0,
        }
