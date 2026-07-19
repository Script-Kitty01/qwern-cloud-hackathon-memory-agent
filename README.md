# MemoryAgent — Qwen Cloud Hackathon (Track 1)

**Memory-augmented LLM gateway powered by Qwen Cloud (DashScope).**

Maintains conversation context across multi-turn interactions using Qwen models as the primary LLM provider, with intelligent model routing, semantic caching, PII protection, and prompt injection defense.

## Architecture

```
Client → FastAPI Server → Auth → Rate Limit → PII Scan → Injection Check
                              ↓
                         Cache? (semantic)
                              ↓
                         Memory Manager (session context)
                              ↓
                         Router → Qwen Cloud (DashScope)
                              ↓
                         Response + Store in Memory
```

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Script-Kitty01/qwern-cloud-hackathon-memory-agent.git
cd qwern-cloud-hackathon-memory-agent
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env — add your DASHSCOPE_API_KEY
```

### 3. Run

```bash
python run.py
# Server starts at http://localhost:8000
```

### 4. Test

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-memory-agent" \
  -d '{
    "messages": [{"role": "user", "content": "Hello! My name is Alice."}],
    "session_id": "demo-session"
  }'

# Follow-up — MemoryAgent remembers Alice's name
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-memory-agent" \
  -d '{
    "messages": [{"role": "user", "content": "What is my name?"}],
    "session_id": "demo-session"
  }'
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat with memory |
| `GET` | `/health` | Health check |
| `GET` | `/sessions/{session_id}` | Get session history |
| `DELETE` | `/sessions/{session_id}` | Clear session memory |

## Qwen Cloud Models

| Model | Input $/1M | Output $/1M | Best For |
|-------|-----------|-------------|----------|
| `qwen-max` | $2.00 | $6.00 | Complex reasoning, code gen |
| `qwen-plus` | $0.80 | $2.00 | Balanced quality/cost |
| `qwen-turbo` | $0.30 | $0.60 | High throughput, simple tasks |
| `qwen2.5-72b-instruct` | ~$1.20 | ~$3.60 | Open-weight flagship |
| `qwen2.5-32b-instruct` | ~$0.60 | ~$1.80 | Mid-tier open-weight |
| `qwen2.5-7b-instruct` | ~$0.15 | ~$0.45 | Lightweight, fast |

## Features

- **Conversation Memory**: Per-session turn history with auto-summarization
- **Smart Routing**: Scores Qwen models by cost, quality, latency, and budget
- **Semantic Cache**: Reuses responses for semantically similar prompts
- **PII Protection**: Detects and masks emails, phones, SSNs, credit cards
- **Injection Defense**: Scores prompts for injection attack patterns
- **Rate Limiting**: Sliding-window per-user rate limiting
- **Structured Logging**: JSON-lines request tracing

## Requirements

- Python 3.12+
- Qwen Cloud (DashScope) API key from [Alibaba Cloud](https://bailian.console.aliyun.com/)
