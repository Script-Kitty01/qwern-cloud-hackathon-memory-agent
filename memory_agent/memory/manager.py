"""Conversation memory manager with vector-based persistent memory.

Features:
- Per-session turn history with auto-summarization
- Vector-based semantic memory for cross-session recall
- Automatic preference extraction from conversations
- Ebbinghaus-style forgetting curve for memory decay
- SQLite-backed persistence for cross-session continuity
- Context window management for Qwen models (up to 32K tokens)
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .vector_store import VectorMemoryStore, Memory


@dataclass
class Turn:
    """A single conversation turn."""
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    tokens: int = 0  # approximate token count


@dataclass
class Session:
    """A conversation session with full history."""
    session_id: str
    turns: list[Turn] = field(default_factory=list)
    summary: str = ""
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    @property
    def total_turns(self) -> int:
        return len(self.turns)

    @property
    def estimated_tokens(self) -> int:
        return sum(t.tokens for t in self.turns)


class MemoryManager:
    """Manages conversation memory across sessions with vector persistence.

    Features:
    - Per-session turn history with auto-summarization
    - Vector-based semantic memory for cross-session recall
    - Automatic preference extraction from conversations
    - Ebbinghaus-style forgetting curve for memory decay
    - SQLite-backed persistence for cross-session continuity
    - Context window management for Qwen models (up to 32K tokens)
    """

    MAX_CONTEXT_TOKENS = 28000  # leave room for response
    DEFAULT_SESSION_TTL = 3600  # 1 hour

    def __init__(
        self,
        max_turns: int = 20,
        summarize_threshold: int = 10,
        session_ttl: int = 3600,
        vector_store: VectorMemoryStore | None = None,
    ) -> None:
        self._sessions: dict[str, Session] = defaultdict(
            lambda: Session(session_id="")
        )
        self.max_turns = max_turns
        self.summarize_threshold = summarize_threshold
        self.session_ttl = session_ttl
        self.vector_store = vector_store or VectorMemoryStore()

    def get_or_create(self, session_id: str) -> Session:
        """Get existing session or create a new one."""
        self._cleanup_expired()
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id=session_id)
        else:
            self._sessions[session_id].last_active = time.time()
        return self._sessions[session_id]

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        """Add a turn to the session history and vector memory."""
        session = self.get_or_create(session_id)
        tokens = self._estimate_tokens(content)
        session.turns.append(Turn(role=role, content=content, tokens=tokens))

        # Store in vector memory for semantic retrieval
        self.vector_store.add(
            session_id=session_id,
            content=content,
            role=role,
        )

        # Auto-extract preferences from user messages
        if role == "user":
            self._maybe_extract_preference(session_id, content)

        # Trim old turns if exceeding max
        while len(session.turns) > self.max_turns:
            removed = session.turns.pop(0)
            # Incorporate into summary
            if session.summary:
                session.summary += f"\n[Earlier] {removed.role}: {removed.content[:200]}"
            else:
                session.summary = f"[Earlier] {removed.role}: {removed.content[:200]}"

        # Auto-summarize if over threshold
        if len(session.turns) >= self.summarize_threshold:
            self._maybe_summarize(session)

    def build_context(
        self, session_id: str, system_prompt: str = "", user_query: str = ""
    ) -> list[dict[str, str]]:
        """Build the message list for the LLM, including memory context.

        Incorporates:
        - System prompt with conversation summary
        - Relevant semantic memories from vector store
        - User preferences from past conversations
        - Recent turns
        """
        session = self.get_or_create(session_id)
        messages = []

        # System prompt with summary context
        full_system = system_prompt

        # Add relevant semantic memories
        if user_query:
            relevant = self.vector_store.search(
                query=user_query,
                session_id=session_id,
                top_k=3,
                min_similarity=0.3,
            )
            if relevant:
                memory_lines = ["[Relevant past context]"]
                for mem, score in relevant:
                    memory_lines.append(f"- {mem.content[:200]} (relevance: {score:.2f})")
                full_system += "\n\n" + "\n".join(memory_lines)

        # Add user preferences
        prefs = self.vector_store.get_preferences(session_id)
        if prefs:
            pref_lines = ["[User preferences]"]
            for p in prefs:
                pref_lines.append(f"- {p.content}")
            full_system += "\n\n" + "\n".join(pref_lines)

        if session.summary:
            full_system += (
                f"\n\n[Conversation history summary]\n{session.summary}"
            )

        if full_system:
            messages.append({"role": "system", "content": full_system.strip()})

        # Recent turns
        for turn in session.turns:
            messages.append({"role": turn.role, "content": turn.content})

        return messages

    def clear(self, session_id: str) -> None:
        """Clear a session's memory (both turns and vector store)."""
        self._sessions.pop(session_id, None)
        # Vector store memories decay naturally; we don't force-delete
        # to preserve cross-session preferences

    def _maybe_extract_preference(self, session_id: str, content: str) -> None:
        """Extract and store user preferences from conversation."""
        lower = content.lower()
        preference_signals = [
            "i prefer", "i like", "i want", "i need", "my favorite",
            "i don't like", "i hate", "always", "never",
            "my name is", "i am", "i work", "remember this",
        ]
        if any(signal in lower for signal in preference_signals):
            self.vector_store.extract_preference(session_id, content)

    def get_stats(self) -> dict:
        """Return combined memory statistics."""
        return {
            "sessions": len(self._sessions),
            "vector_store": self.vector_store.stats(),
        }

    def _maybe_summarize(self, session: Session) -> None:
        """Compress older turns into the summary.

        In production, this would call a cheap model (qwen-turbo) to
        generate a proper summary. For the hackathon, we use a simple
        concatenation approach.
        """
        if len(session.turns) <= self.summarize_threshold:
            return

        # Keep the most recent turns, summarize the rest
        keep_recent = max(4, self.summarize_threshold // 2)
        to_summarize = session.turns[:-keep_recent]
        session.turns = session.turns[-keep_recent:]

        summary_parts = []
        for turn in to_summarize:
            summary_parts.append(f"{turn.role}: {turn.content[:150]}")

        new_summary = " | ".join(summary_parts)
        if session.summary:
            session.summary = f"{session.summary}\n[Then] {new_summary}"
        else:
            session.summary = f"[History] {new_summary}"

    def _cleanup_expired(self) -> None:
        """Remove sessions that have been inactive too long."""
        now = time.time()
        expired = [
            sid for sid, s in self._sessions.items()
            if now - s.last_active > self.session_ttl
        ]
        for sid in expired:
            del self._sessions[sid]

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token estimation: ~4 chars per token."""
        return max(1, len(text) // 4)
