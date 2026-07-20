"""MemoryAgent configuration — Qwen Cloud primary provider.

All secrets come from environment / .env file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "memory_agent.db"
LOG_DIR = DATA_DIR / "logs"


@dataclass
class ProviderConfig:
    """Configuration for one LLM provider."""
    name: str
    api_key: str
    base_url: str
    models: list[str] = field(default_factory=list)
    cost_per_1m_input: float = 0.0
    cost_per_1m_output: float = 0.0


@dataclass
class MemoryAgentConfig:
    """Top-level MemoryAgent configuration."""

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False

    # Auth
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    api_key_header: str = "X-API-Key"

    # Rate limiting
    rate_limit_per_minute: int = 60
    rate_limit_burst: int = 10

    # Cache
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    cache_similarity_threshold: float = 0.92

    # Security
    pii_scan_enabled: bool = True
    pii_mask_enabled: bool = True
    prompt_injection_check: bool = True

    # Budget
    budget_enabled: bool = True
    default_monthly_budget_usd: float = 100.0

    # Routing
    routing_strategy: str = "scored"
    fallback_enabled: bool = True
    max_retries: int = 2

    # Memory
    memory_enabled: bool = True
    memory_max_turns: int = 20
    memory_summarize_threshold: int = 10

    # Providers
    providers: list[ProviderConfig] = field(default_factory=list)

    # Observability
    log_level: str = "INFO"
    log_format: str = "json"
    log_dir: str = ""


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader."""
    env_path = BASE_DIR / path
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def load_config() -> MemoryAgentConfig:
    """Build MemoryAgentConfig from environment variables."""
    _load_dotenv()

    cfg = MemoryAgentConfig(
        host=os.environ.get("GATEWAY_HOST", "0.0.0.0"),
        port=int(os.environ.get("GATEWAY_PORT", "8000")),
        debug=os.environ.get("GATEWAY_DEBUG", "").lower() == "true",
        jwt_secret=os.environ.get("JWT_SECRET", "dev-secret-change-me"),
        jwt_expire_minutes=int(os.environ.get("JWT_EXPIRE_MINUTES", "60")),
        rate_limit_per_minute=int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60")),
        rate_limit_burst=int(os.environ.get("RATE_LIMIT_BURST", "10")),
        cache_enabled=os.environ.get("CACHE_ENABLED", "true").lower() == "true",
        cache_ttl_seconds=int(os.environ.get("CACHE_TTL_SECONDS", "3600")),
        cache_similarity_threshold=float(os.environ.get("CACHE_SIMILARITY_THRESHOLD", "0.92")),
        pii_scan_enabled=os.environ.get("PII_SCAN_ENABLED", "true").lower() == "true",
        pii_mask_enabled=os.environ.get("PII_MASK_ENABLED", "true").lower() == "true",
        prompt_injection_check=os.environ.get("PROMPT_INJECTION_CHECK", "true").lower() == "true",
        budget_enabled=os.environ.get("BUDGET_ENABLED", "true").lower() == "true",
        default_monthly_budget_usd=float(os.environ.get("DEFAULT_MONTHLY_BUDGET_USD", "100.0")),
        routing_strategy=os.environ.get("ROUTING_STRATEGY", "scored"),
        fallback_enabled=os.environ.get("FALLBACK_ENABLED", "true").lower() == "true",
        max_retries=int(os.environ.get("MAX_RETRIES", "2")),
        memory_enabled=os.environ.get("MEMORY_ENABLED", "true").lower() == "true",
        memory_max_turns=int(os.environ.get("MEMORY_MAX_TURNS", "20")),
        memory_summarize_threshold=int(os.environ.get("MEMORY_SUMMARIZE_THRESHOLD", "10")),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
        log_format=os.environ.get("LOG_FORMAT", "json"),
        log_dir=os.environ.get("LOG_DIR", str(LOG_DIR)),
    )

    # --- Qwen Cloud (primary provider) ---
    qwen_key = os.environ.get("DASHSCOPE_API_KEY", "")
    qwen_base = os.environ.get("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    qwen_models_raw = os.environ.get("QWEN_MODELS", "qwen-max,qwen-plus,qwen-turbo")
    qwen_models = [m.strip() for m in qwen_models_raw.split(",") if m.strip()]

    if qwen_key:
        cfg.providers.append(ProviderConfig(
            name="qwen",
            api_key=qwen_key,
            base_url=qwen_base,
            models=qwen_models,
            cost_per_1m_input=float(os.environ.get("QWEN_COST_INPUT", "2.0")),
            cost_per_1m_output=float(os.environ.get("QWEN_COST_OUTPUT", "6.0")),
        ))

    # --- Optional: OpenAI ---
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    if openai_key:
        openai_models_raw = os.environ.get("OPENAI_MODELS", "gpt-4o-mini")
        cfg.providers.append(ProviderConfig(
            name="openai",
            api_key=openai_key,
            base_url=os.environ.get("OPENAI_BASE_URL", ""),
            models=[m.strip() for m in openai_models_raw.split(",") if m.strip()],
            cost_per_1m_input=float(os.environ.get("OPENAI_COST_INPUT", "0.15")),
            cost_per_1m_output=float(os.environ.get("OPENAI_COST_OUTPUT", "0.60")),
        ))

    return cfg
