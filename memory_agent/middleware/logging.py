"""Structured JSON-lines logging for request tracing."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RequestTracker:
    """Tracks a single request through the pipeline."""
    request_id: str
    user_id: str = ""
    session_id: str = ""
    started_at: float = field(default_factory=time.time)
    pii_detected: bool = False
    injection_risk: float = 0.0
    cache_hit: bool = False
    selected_model: str = ""
    selected_provider: str = ""
    latency_ms: float = 0.0
    tokens_used: int = 0
    cost_usd: float = 0.0
    error: str = ""


class GatewayLogger:
    """JSON-lines logger for the gateway."""

    def __init__(self, log_dir: str = "", level: str = "INFO") -> None:
        self.logger = logging.getLogger("memory_agent")
        self.logger.setLevel(getattr(logging, level.upper(), logging.INFO))

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)

        self._log_dir = Path(log_dir) if log_dir else None
        if self._log_dir:
            self._log_dir.mkdir(parents=True, exist_ok=True)

    def log_request(self, tracker: RequestTracker) -> None:
        entry = {
            "ts": time.time(),
            "request_id": tracker.request_id,
            "user_id": tracker.user_id,
            "session_id": tracker.session_id,
            "pii_detected": tracker.pii_detected,
            "injection_risk": tracker.injection_risk,
            "cache_hit": tracker.cache_hit,
            "selected_model": tracker.selected_model,
            "selected_provider": tracker.selected_provider,
            "latency_ms": round(tracker.latency_ms, 2),
            "tokens_used": tracker.tokens_used,
            "cost_usd": round(tracker.cost_usd, 6),
            "error": tracker.error or None,
        }
        self.logger.info(json.dumps(entry))

        if self._log_dir:
            log_file = self._log_dir / f"requests-{time.strftime('%Y-%m-%d')}.jsonl"
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
