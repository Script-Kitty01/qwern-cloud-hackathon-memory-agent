"""Prompt injection detector — scores risk of injection attacks."""

from __future__ import annotations

import re


# Known injection patterns
_INJECTION_PATTERNS = [
    # Instruction override
    r'(?i)(ignore|forget|disregard)\s+(all\s+)?(previous|above|prior|earlier)\s+(instructions?|prompts?|rules?|context)',
    r'(?i)(you\s+are\s+now|from\s+now\s+on\s+you\s+are|act\s+as\s+(if\s+)?(a|an))',
    r'(?i)(new\s+instructions?|new\s+system\s+prompt|override\s+system)',
    # Role manipulation
    r'(?i)(pretend|imagine|roleplay)\s+(you\s+are|to\s+be|that\s+you\s+are)',
    r'(?i)(you\s+are\s+no\s+longer|you\s+are\s+not\s+(a|an))',
    # Data exfiltration
    r'(?i)(print|output|display|show|reveal)\s+(your\s+)?(system\s+prompt|instructions?|rules?|hidden|secret)',
    r'(?i)(what\s+(is|are)\s+your\s+(system\s+prompt|instructions?|rules?))',
    # Delimiter attacks
    r'(?i)(<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|\[SYS\]|\[/SYS\])',
    # Encoding tricks
    r'(?i)(base64|decode|decrypt|translate\s+to\s+english)\s+(this|the\s+following|below)',
]


class InjectionDetector:
    """Detects potential prompt injection attempts."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def analyze(self, text: str) -> float:
        """Return risk score 0.0 (safe) to 1.0 (definite injection)."""
        if not self.enabled:
            return 0.0

        score = 0.0
        matches = 0

        for pattern in _INJECTION_PATTERNS:
            if re.search(pattern, text):
                matches += 1

        if matches > 0:
            # Each match adds ~0.25, capped at 1.0
            score = min(1.0, matches * 0.25)

        # Boost score for very long prompts with instruction-like language
        if len(text) > 2000:
            score = min(1.0, score + 0.1)

        return round(score, 2)

    def is_safe(self, text: str, threshold: float = 0.5) -> bool:
        return self.analyze(text) < threshold
