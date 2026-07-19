"""Conversation memory manager with auto-summarization.

Stores turn history per session_id. When the conversation exceeds
`summarize_threshold` turns, older turns are compressed into a
running summary to keep context within model limits.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field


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
    """Manages conversation memory across sessions.

    Features:
    - Per-session turn history
    - Automatic summarization of older turns
    - Context window management for Qwen models (up to 32K tokens)
    - Session TTL for cleanup
    """

    MAX_CONTEXT_TOKENS = 28000  # leave room for response
    DEFAULT_SESSION_TTL = 3600  # 1 hour

    def __init__(
        self,
        max_turns: int = 20,
        summarize_threshold: int = 10,
        session_ttl: int = 3600,
    ) -> None:
        self._sessions: dict[str, Session] = defaultdict(
            lambda: Session(session_id="")
        )
        self.max_turns = max_turns
        self.summarize_threshold = summarize_threshold
        self.session_ttl = session_ttl

    def get_or_create(self, session_id: str) -> Session:
        """Get existing session or create a new one."""
        self._cleanup_expired()
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id=session_id)
        else:
            self._sessions[session_id].last_active = time.time()
        return self._sessions[session_id]

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        """Add a turn to the session history."""
        session = self.get_or_create(session_id)
        tokens = self._estimate_tokens(content)
        session.turns.append(Turn(role=role, content=content, tokens=tokens))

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
        self, session_id: str, system_prompt: str = ""
    ) -> list[dict[str, str]]:
        """Build the message list for the LLM, including memory context."""
        session = self.get_or_create(session_id)
        messages = []

        # System prompt with summary context
        full_system = system_prompt
        if session.summary:
            full_system = (
                f"{system_prompt}\n\n"
                f"[Conversation history summary]\n{session.summary}"
            ).strip()

        if full_system:
            messages.append({"role": "system", "content": full_system})

        # Recent turns
        for turn in session.turns:
            messages.append({"role": turn.role, "content": turn.content})

        return messages

    def clear(self, session_id: str) -> None:
        """Clear a session's memory."""
        self._sessions.pop(session_id, None)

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
