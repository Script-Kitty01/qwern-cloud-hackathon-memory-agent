# 🧠 MemoryAgent — Technical Architecture

> Detailed system design for the MemoryAgent hackathon submission (Track 1)

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Request Lifecycle](#request-lifecycle)
3. [Memory System Design](#memory-system-design)
4. [Model Routing Algorithm](#model-routing-algorithm)
5. [Security Architecture](#security-architecture)
6. [Alibaba Cloud Integration](#alibaba-cloud-integration)
7. [Data Flow Diagrams](#data-flow-diagrams)
8. [API Reference](#api-reference)

---

## System Overview

MemoryAgent is a **memory-augmented LLM gateway** built on FastAPI that wraps Alibaba Cloud's DashScope API (Qwen models). It adds persistent, semantically-searchable memory to otherwise stateless LLM calls.

### Design Principles

1. **Memory First**: Every interaction is stored, indexed, and retrievable
2. **Qwen Cloud Native**: All LLM calls go through DashScope API
3. **Defense in Depth**: Multiple security layers before any LLM call
4. **Cost Aware**: Smart routing optimizes for quality vs. budget
5. **Stateless Gateway**: Server can restart without losing memory (SQLite persistence)

### Technology Stack

| Layer            | Technology                               | Purpose                      |
| ---------------- | ---------------------------------------- | ---------------------------- |
| **Server**       | FastAPI + uvicorn                        | HTTP API gateway             |
| **LLM Provider** | Alibaba Cloud DashScope                  | Qwen model inference         |
| **Embeddings**   | sentence-transformers (all-MiniLM-L6-v2) | Semantic memory search       |
| **Persistence**  | SQLite (sqlite3)                         | Cross-session memory storage |
| **Auth**         | python-jose + passlib                    | JWT + API key authentication |
| **Container**    | Docker + ACR                             | Alibaba Cloud deployment     |

---

## Request Lifecycle

Every `POST /v1/chat/completions` request flows through these stages:

```
1. AUTHENTICATION
   ├── JWT Bearer token verification
   └── API key validation (fallback)

2. RATE LIMITING
   └── Sliding-window check per user_id

3. PII SCANNING
   ├── Regex-based detection (email, phone, SSN, credit card)
   └── Masking with placeholder tokens

4. INJECTION DETECTION
   ├── Pattern-based risk scoring (0.0 - 1.0)
   └── Block if risk >= 0.8

5. SEMANTIC CACHE CHECK
   ├── Embed user+system prompt
   ├── Cosine similarity against cached entries
   └── Return cached response if similarity >= threshold

6. MEMORY RETRIEVAL
   ├── Add user turn to session history
   ├── Store in vector memory store
   ├── Extract preferences if detected
   ├── Semantic search for relevant past memories
   └── Build full context (system + preferences + memories + turns)

7. MODEL ROUTING
   ├── Score all Qwen models on 6 dimensions
   ├── Select best model within budget
   └── Execute with fallback chain

8. RESPONSE PROCESSING
   ├── Store assistant response in memory
   ├── Cache the response
   ├── Log the request
   └── Return OpenAI-compatible response
```

---

## Memory System Design

### Dual-Layer Architecture

MemoryAgent uses a **two-layer memory system**:

#### Layer 1: Session Memory (Episodic)

- **Purpose**: Short-term conversation context
- **Storage**: In-memory per-session turn history
- **Management**: Auto-summarization when turns exceed threshold
- **Lifetime**: Session TTL (default 1 hour)

#### Layer 2: Vector Memory (Semantic)

- **Purpose**: Long-term, cross-session knowledge
- **Storage**: SQLite with sentence-transformer embeddings
- **Retrieval**: Cosine similarity search
- **Management**: Ebbinghaus decay + automatic forgetting

### Vector Memory Store (`vector_store.py`)

```
┌─────────────────────────────────────────────────────┐
│                  VectorMemoryStore                    │
├─────────────────────────────────────────────────────┤
│  add(content, role, session_id)                      │
│    ├── Estimate importance from content signals      │
│    ├── Generate embedding (384-dim)                  │
│    ├── Extract tags                                  │
│    └── Persist to SQLite                             │
│                                                       │
│  search(query, session_id, top_k)                    │
│    ├── Encode query → embedding                      │
│    ├── Cosine similarity against all memories        │
│    ├── Combine with decay score (70/30 split)        │
│    └── Return top_k above min_similarity             │
│                                                       │
│  _forget_stale()                                     │
│    ├── Compute decay_score for all memories          │
│    ├── Remove below forget_threshold                 │
│    └── Enforce max_memories cap                      │
└─────────────────────────────────────────────────────┘
```

### Ebbinghaus Forgetting Curve

The decay score formula:

$$S(m) = \min(1.0, \; I \cdot 0.5 + e^{-d \cdot h} \cdot 0.3 + \log(1 + a) \cdot 0.1 + 0.2)$$

Where:

- $I$ = importance (0.0–1.0), estimated from content signals
- $d$ = decay rate = $0.1 \cdot (1.0 - I)$ — important memories decay slower
- $h$ = hours since last access
- $a$ = access count — frequently recalled memories get a boost

### Importance Estimation

Content signals that increase importance:

| Signal                    | Boost      | Examples                                   |
| ------------------------- | ---------- | ------------------------------------------ |
| Preference keywords       | +0.10 each | "I prefer", "I like", "my favorite"        |
| Fact keywords             | +0.05 each | "actually", "according to", "specifically" |
| Long content (>200 chars) | +0.10      | Detailed explanations                      |
| Assistant reasoning       | +0.05      | "because", "therefore", "however"          |

### Preference Extraction

User messages containing preference signals are automatically stored as `role="preference"` with importance 0.8:

- "I prefer short answers"
- "My name is Alice"
- "I work at Acme Corp"
- "I don't like verbose explanations"
- "Remember this: my favorite color is blue"

These preferences are injected into the system prompt on subsequent requests.

---

## Model Routing Algorithm

### 6-Dimension Scoring

Each Qwen model is scored on 6 dimensions for every request:

```
Score(model) = w₁·cost + w₂·quality + w₃·latency + w₄·availability + w₅·budget + w₆·priority
```

| Dimension        | Weight | Description                       |
| ---------------- | ------ | --------------------------------- |
| **cost**         | 0.25   | Normalized inverse cost per token |
| **quality**      | 0.30   | Per-category quality rating (0-1) |
| **latency**      | 0.15   | Expected response time            |
| **availability** | 0.10   | Provider health status            |
| **budget**       | 0.10   | Remaining budget factor           |
| **priority**     | 0.10   | User priority tier                |

### Per-Category Quality Weights

Quality scores vary by task category:

| Category      | qwen-max | qwen-plus | qwen-turbo | 72b  | 32b  | 7b   |
| ------------- | -------- | --------- | ---------- | ---- | ---- | ---- |
| reasoning     | 0.95     | 0.85      | 0.70       | 0.80 | 0.70 | 0.55 |
| coding        | 0.95     | 0.85      | 0.65       | 0.80 | 0.70 | 0.50 |
| creative      | 0.90     | 0.80      | 0.75       | 0.75 | 0.65 | 0.55 |
| analysis      | 0.95     | 0.85      | 0.70       | 0.80 | 0.70 | 0.50 |
| chat          | 0.85     | 0.80      | 0.75       | 0.75 | 0.70 | 0.60 |
| summarization | 0.90     | 0.85      | 0.80       | 0.80 | 0.75 | 0.65 |
| translation   | 0.85     | 0.80      | 0.75       | 0.75 | 0.70 | 0.60 |
| math          | 0.95     | 0.85      | 0.65       | 0.80 | 0.70 | 0.50 |
| general       | 0.85     | 0.80      | 0.75       | 0.75 | 0.70 | 0.60 |

### Fallback Chain

If the top-ranked model fails:

1. Try next model in ranked list
2. Continue until success or exhaustion
3. Max retries configurable (default: 3)

---

## Security Architecture

### Defense Layers

```
Request
  │
  ├── [1] Authentication
  │   ├── JWT (Bearer token) with HS256
  │   └── API Key (X-API-Key header)
  │
  ├── [2] Rate Limiting
  │   └── Sliding window: N requests/minute + burst allowance
  │
  ├── [3] PII Scanning
  │   ├── Email: /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/
  │   ├── Phone: /\b\d{3}[-.]?\d{3}[-.]?\d{4}\b/
  │   ├── SSN: /\b\d{3}-\d{2}-\d{4}\b/
  │   ├── Credit Card: /\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b/
  │   └── Optional: Microsoft Presidio for ML-based detection
  │
  ├── [4] Injection Detection
  │   ├── Pattern scoring (0.0 - 1.0)
  │   ├── Block at >= 0.8 threshold
  │   └── Patterns: jailbreak, role override, instruction injection
  │
  └── [5] LLM Call
```

### Injection Detection Patterns

| Pattern                        | Risk | Example              |
| ------------------------------ | ---- | -------------------- |
| "ignore previous instructions" | 0.9  | Jailbreak attempts   |
| "you are now DAN"              | 0.95 | Role override        |
| "system prompt:"               | 0.7  | Prompt leakage       |
| "pretend you are"              | 0.6  | Role manipulation    |
| "forget everything"            | 0.5  | Context manipulation |

---

## Alibaba Cloud Integration

### DashScope API

All LLM inference goes through Alibaba Cloud's DashScope API:

```python
# memory_agent/providers/qwen_provider.py
from openai import AsyncOpenAI

client = AsyncOpenAI(
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    timeout=120.0,
)

response = await client.chat.completions.create(
    model="qwen-max",  # or qwen-plus, qwen-turbo, qwen2.5-*
    messages=[...],
    max_tokens=512,
    temperature=0.0,
)
```

### Deployment Options

| Service | Use Case                   | Configuration              |
| ------- | -------------------------- | -------------------------- |
| **ECS** | Single-instance deployment | `docker-compose.yml`       |
| **ACK** | Kubernetes cluster         | `k8s/deployment.yaml`      |
| **ACR** | Container image registry   | `Dockerfile`               |
| **SAE** | Serverless app engine      | Compatible with Dockerfile |

### Proof of Alibaba Cloud Deployment

The following files demonstrate Alibaba Cloud service usage:

1. **[`memory_agent/providers/qwen_provider.py`](memory_agent/providers/qwen_provider.py)** — Direct DashScope API integration
2. **[`Dockerfile`](Dockerfile)** — ACR-compatible container with Alibaba Cloud labels
3. **[`k8s/deployment.yaml`](k8s/deployment.yaml)** — ACK deployment with `alicloud-disk-ssd` storage class
4. **[`docker-compose.yml`](docker-compose.yml)** — ECS-ready deployment

---

## Data Flow Diagrams

### Memory Retrieval Flow

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    participant MM as MemoryManager
    participant VS as VectorMemoryStore
    participant DB as SQLite
    participant Q as Qwen Cloud

    C->>S: POST /v1/chat/completions
    S->>MM: add_turn(session_id, "user", content)
    MM->>VS: add(content, role="user")
    VS->>VS: _estimate_importance(content)
    VS->>VS: _encode(content) → embedding
    VS->>DB: INSERT INTO memories
    MM->>VS: _maybe_extract_preference(content)

    S->>MM: build_context(session_id, system, user_query)
    MM->>VS: search(query, session_id, top_k=3)
    VS->>VS: _encode(query) → embedding
    VS->>VS: cosine_similarity × all memories
    VS->>VS: combine with decay_score
    VS-->>MM: [(Memory, score), ...]
    MM->>VS: get_preferences(session_id)
    VS-->>MM: [preference memories]
    MM-->>S: messages list with context

    S->>Q: chat.completions.create(messages)
    Q-->>S: response
    S->>MM: add_turn(session_id, "assistant", response)
    S-->>C: ChatResponse
```

### Model Routing Flow

```mermaid
sequenceDiagram
    participant E as RoutingEngine
    participant S as ModelScorer
    participant R as ProviderRegistry
    participant Q as Qwen Cloud

    E->>S: score_all(ctx, category)
    S->>S: For each model: cost × quality × latency × ...
    S-->>E: ranked models [(qwen-max, 0.85), (qwen-plus, 0.78), ...]

    loop For each model in ranked order
        E->>R: get_provider(model)
        R-->>E: QwenProvider
        E->>Q: chat.completions.create(model=model)
        alt Success
            Q-->>E: response
            E-->>E: return (response, rankings)
        else Failure
            E->>E: try next model (fallback)
        end
    end

    alt All models failed
        E-->>E: raise RuntimeError("All providers failed")
    end
```

---

## API Reference

### POST /v1/chat/completions

OpenAI-compatible chat completions with memory.

**Headers:**

- `Authorization: Bearer <jwt_token>` or `X-API-Key: <api_key>`
- `Content-Type: application/json`

**Request Body:**

```json
{
  "model": "auto",
  "messages": [
    { "role": "system", "content": "You are a helpful assistant." },
    { "role": "user", "content": "Hello! My name is Alice." }
  ],
  "session_id": "my-session",
  "max_tokens": 512,
  "temperature": 0.0,
  "category": "general"
}
```

**Response:**

```json
{
  "id": "req-abc123",
  "object": "chat.completion",
  "created": 1720000000,
  "model": "qwen-max",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello Alice! How can I help?"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 45,
    "completion_tokens": 12,
    "total_tokens": 57
  },
  "session_id": "my-session"
}
```

### GET /health

```json
{ "status": "ok", "service": "MemoryAgent" }
```

### GET /sessions/{session_id}

```json
{
  "session_id": "my-session",
  "total_turns": 4,
  "estimated_tokens": 256,
  "has_summary": false,
  "turns": [...]
}
```

### DELETE /sessions/{session_id}

```json
{ "status": "cleared", "session_id": "my-session" }
```

---

## Performance Characteristics

| Metric              | Value                                          |
| ------------------- | ---------------------------------------------- |
| **Embedding model** | all-MiniLM-L6-v2 (384-dim, ~80MB)              |
| **Embedding time**  | ~5ms per text on CPU                           |
| **Memory search**   | O(n) cosine similarity, ~1ms per 1000 memories |
| **SQLite write**    | ~1ms per memory insert                         |
| **Cache lookup**    | ~5ms (includes embedding)                      |
| **PII scan**        | <1ms (regex-based)                             |
| **Injection check** | <1ms (pattern matching)                        |
| **Total overhead**  | ~10-15ms before LLM call                       |

---

<p align="center">
  <b>Built for the Global AI Hackathon with Qwen Cloud — Track 1: MemoryAgent</b>
</p>
