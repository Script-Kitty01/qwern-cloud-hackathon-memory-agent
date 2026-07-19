"""Memory layer — maintains conversation context across turns.

The MemoryManager stores conversation history per session, supports
automatic summarization when context exceeds thresholds, and provides
context-aware prompt construction for Qwen Cloud models.
"""
