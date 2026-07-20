"""MemoryAgent server — FastAPI gateway with Qwen Cloud + conversation memory.

POST /v1/chat/completions — OpenAI-compatible chat endpoint with memory
GET /health — health check
GET /sessions/{session_id} — get session history
DELETE /sessions/{session_id} — clear session memory
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import load_config, MemoryAgentConfig
from .providers.registry import ProviderRegistry
from .routing.scorer import ModelScorer, RoutingContext, TaskCategory
from .routing.engine import RoutingEngine
from .middleware.auth import AuthManager, User
from .middleware.rate_limiter import RateLimiter
from .middleware.logging import GatewayLogger, RequestTracker
from .security.pii_scanner import PIIScanner
from .security.injection_detector import InjectionDetector
from .cache.semantic_cache import SemanticCache
from .memory.manager import MemoryManager


# --- Lifespan ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load config, create all components. Shutdown: cleanup."""
    cfg = load_config()
    registry = ProviderRegistry(cfg)
    scorer = ModelScorer(registry)
    engine = RoutingEngine(
        registry, scorer,
        fallback_enabled=cfg.fallback_enabled,
        max_retries=cfg.max_retries,
    )
    auth = AuthManager(
        jwt_secret=cfg.jwt_secret,
        jwt_algorithm=cfg.jwt_algorithm,
        jwt_expire_minutes=cfg.jwt_expire_minutes,
        api_key_header=cfg.api_key_header,
    )
    rate_limiter = RateLimiter(
        max_per_minute=cfg.rate_limit_per_minute,
        burst=cfg.rate_limit_burst,
    )
    logger = GatewayLogger(log_dir=cfg.log_dir or "", level=cfg.log_level)
    pii_scanner = PIIScanner(enabled=cfg.pii_scan_enabled, mask_enabled=cfg.pii_mask_enabled)
    injection_detector = InjectionDetector(enabled=cfg.prompt_injection_check)
    cache = SemanticCache(
        enabled=cfg.cache_enabled,
        ttl_seconds=cfg.cache_ttl_seconds,
        similarity_threshold=cfg.cache_similarity_threshold,
    )
    memory = MemoryManager(
        max_turns=cfg.memory_max_turns,
        summarize_threshold=cfg.memory_summarize_threshold,
    )

    # Register a default dev API key
    auth.register_api_key("dev-key-memory-agent", User(
        user_id="dev-user",
        department="default",
        priority=0,
        monthly_budget_usd=cfg.default_monthly_budget_usd,
        remaining_budget_usd=cfg.default_monthly_budget_usd,
    ))

    app.state.cfg = cfg
    app.state.registry = registry
    app.state.scorer = scorer
    app.state.engine = engine
    app.state.auth = auth
    app.state.rate_limiter = rate_limiter
    app.state.logger = logger
    app.state.pii_scanner = pii_scanner
    app.state.injection_detector = injection_detector
    app.state.cache = cache
    app.state.memory = memory

    yield


app = FastAPI(
    title="MemoryAgent",
    description="Qwen Cloud powered memory-augmented LLM gateway — Track 1 Hackathon",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Auth dependency ---

async def get_current_user(request: Request) -> User:
    auth: AuthManager = request.app.state.auth
    auth_header = request.headers.get("Authorization", "")
    api_key = request.headers.get(auth.api_key_header, "")

    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
        user = auth.verify_jwt(token)
        if user:
            return user

    if api_key:
        user = auth.validate_api_key(api_key)
        if user:
            return user

    raise HTTPException(status_code=401, detail="Invalid or missing credentials")


# --- Request/Response models ---

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "auto"  # "auto" = let router decide
    messages: list[Message]
    session_id: Optional[str] = None
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    category: str = "general"


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[dict]
    usage: dict
    session_id: Optional[str] = None


# --- Endpoints ---

@app.get("/health")
async def health():
    return {"status": "ok", "service": "MemoryAgent"}


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(
    req: ChatRequest,
    request: Request,
    user: User = Depends(get_current_user),
):
    """OpenAI-compatible chat completions with memory."""
    cfg: MemoryAgentConfig = request.app.state
    rate_limiter: RateLimiter = request.app.state.rate_limiter
    pii_scanner: PIIScanner = request.app.state.pii_scanner
    injection_detector: InjectionDetector = request.app.state.injection_detector
    cache: SemanticCache = request.app.state.cache
    memory: MemoryManager = request.app.state.memory
    engine: RoutingEngine = request.app.state.engine
    logger: GatewayLogger = request.app.state.logger

    tracker = RequestTracker(
        request_id=str(uuid.uuid4()),
        user_id=user.user_id,
        session_id=req.session_id or "",
    )

    # 1. Rate limit
    if not rate_limiter.check(user.user_id):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    # 2. Extract user message
    user_message = ""
    system_message = ""
    for msg in req.messages:
        if msg.role == "system":
            system_message = msg.content
        elif msg.role == "user":
            user_message = msg.content

    if not user_message:
        raise HTTPException(status_code=400, detail="No user message provided")

    # 3. PII scan
    masked_prompt, pii_detected = pii_scanner.scan_and_mask(user_message)
    tracker.pii_detected = pii_detected

    # 4. Injection check
    injection_risk = injection_detector.analyze(user_message)
    tracker.injection_risk = injection_risk
    if injection_risk >= 0.8:
        raise HTTPException(status_code=400, detail="Prompt injection detected")

    # 5. Cache check
    cache_key = f"{system_message}|{masked_prompt}"
    cached = cache.get(cache_key)
    if cached:
        tracker.cache_hit = True
        tracker.latency_ms = 0
        logger.log_request(tracker)
        import time as _time
        return ChatResponse(
            id=tracker.request_id,
            created=int(_time.time()),
            model="cache",
            choices=[{"index": 0, "message": {"role": "assistant", "content": cached}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            session_id=req.session_id,
        )

    # 6. Build context with memory
    session_id = req.session_id or tracker.request_id
    tracker.session_id = session_id

    # Add user turn to memory
    memory.add_turn(session_id, "user", masked_prompt)

    # Build full context from memory (with semantic vector search)
    context_messages = memory.build_context(session_id, system_message, user_query=masked_prompt)

    # 7. Route and execute
    ctx = RoutingContext(
        category=req.category,
        user_priority=user.priority,
        remaining_budget_usd=user.remaining_budget_usd,
        monthly_budget_usd=user.monthly_budget_usd,
    )

    try:
        resp, rankings = await engine.decide_and_execute(
            ctx=ctx,
            system=system_message,
            user=masked_prompt,
            messages=context_messages,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except RuntimeError as e:
        tracker.error = str(e)
        logger.log_request(tracker)
        raise HTTPException(status_code=502, detail=str(e))

    # 8. Add assistant turn to memory
    memory.add_turn(session_id, "assistant", resp.text)

    # 9. Cache the response
    cache.set(cache_key, resp.text)

    # 10. Log
    tracker.selected_model = resp.model
    tracker.selected_provider = resp.provider
    tracker.latency_ms = resp.latency_ms
    tracker.tokens_used = resp.total_tokens
    tracker.cost_usd = resp.cost_usd
    logger.log_request(tracker)

    import time as _time
    return ChatResponse(
        id=tracker.request_id,
        created=int(_time.time()),
        model=resp.model,
        choices=[{
            "index": 0,
            "message": {"role": "assistant", "content": resp.text},
            "finish_reason": resp.finish_reason,
        }],
        usage={
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "total_tokens": resp.total_tokens,
        },
        session_id=session_id,
    )


@app.get("/sessions/{session_id}")
async def get_session(session_id: str, request: Request, user: User = Depends(get_current_user)):
    """Get conversation history for a session."""
    memory: MemoryManager = request.app.state.memory
    session = memory.get_or_create(session_id)
    return {
        "session_id": session.session_id,
        "total_turns": session.total_turns,
        "estimated_tokens": session.estimated_tokens,
        "has_summary": bool(session.summary),
        "turns": [
            {"role": t.role, "content": t.content, "timestamp": t.timestamp}
            for t in session.turns
        ],
    }


@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str, request: Request, user: User = Depends(get_current_user)):
    """Clear a session's memory."""
    memory: MemoryManager = request.app.state.memory
    memory.clear(session_id)
    return {"status": "cleared", "session_id": session_id}
