"""PII scanner — detects and masks personally identifiable information."""

from __future__ import annotations

import re
from typing import Optional


# Regex patterns for common PII types
_PII_PATTERNS: dict[str, str] = {
    "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    "phone": r'\b(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b',
    "ssn": r'\b\d{3}-\d{2}-\d{4}\b',
    "credit_card": r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
    "ip_address": r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
}


class PIIScanner:
    """Scans text for PII and optionally masks it."""

    def __init__(self, enabled: bool = True, mask_enabled: bool = True) -> None:
        self.enabled = enabled
        self.mask_enabled = mask_enabled
        self._presidio_available = False
        self._try_load_presidio()

    def _try_load_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine  # noqa: F401
            from presidio_anonymizer import AnonymizerEngine  # noqa: F401
            self._presidio_available = True
        except ImportError:
            pass

    def scan(self, text: str) -> dict[str, list[str]]:
        """Scan text and return detected PII by type."""
        if not self.enabled:
            return {}

        findings: dict[str, list[str]] = {}

        if self._presidio_available:
            try:
                from presidio_analyzer import AnalyzerEngine
                analyzer = AnalyzerEngine()
                results = analyzer.analyze(text=text, language="en")
                for r in results:
                    findings.setdefault(r.entity_type, []).append(text[r.start:r.end])
                return findings
            except Exception:
                pass

        # Regex fallback
        for pii_type, pattern in _PII_PATTERNS.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if isinstance(matches[0], tuple) if matches else False:
                matches = ["".join(m) for m in matches]
            if matches:
                findings[pii_type] = matches

        return findings

    def scan_and_mask(self, text: str) -> tuple[str, bool]:
        """Scan for PII and return (masked_text, pii_detected)."""
        if not self.enabled:
            return text, False

        findings = self.scan(text)
        if not findings:
            return text, False

        if not self.mask_enabled:
            return text, True

        masked = text
        for pii_type, matches in findings.items():
            for match in matches:
                masked = masked.replace(match, f"[{pii_type.upper()}]")

        return masked, True
