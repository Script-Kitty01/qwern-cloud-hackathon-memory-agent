"""Sliding-window rate limiter."""

from __future__ import annotations

import time
from collections import defaultdict


class RateLimiter:
    """Simple sliding-window rate limiter per user."""

    def __init__(self, max_per_minute: int = 60, burst: int = 10) -> None:
        self.max_per_minute = max_per_minute
        self.burst = burst
        self._windows: dict[str, list[float]] = defaultdict(list)

    def check(self, user_id: str) -> bool:
        """Returns True if request is allowed, False if rate limited."""
        now = time.time()
        window_start = now - 60.0

        # Clean old entries
        self._windows[user_id] = [
            t for t in self._windows[user_id] if t > window_start
        ]

        current = len(self._windows[user_id])

        # Burst: allow up to burst additional requests in the first second
        recent_second = [t for t in self._windows[user_id] if t > now - 1.0]
        if len(recent_second) >= self.burst:
            return False

        if current >= self.max_per_minute:
            return False

        self._windows[user_id].append(now)
        return True

    def remaining(self, user_id: str) -> int:
        now = time.time()
        window_start = now - 60.0
        self._windows[user_id] = [
            t for t in self._windows[user_id] if t > window_start
        ]
        return max(0, self.max_per_minute - len(self._windows[user_id]))
