# 🧠 MemoryAgent — Qwen Cloud Hackathon Submission

> **Track 1: MemoryAgent** — Global AI Hackathon with Qwen Cloud
>
> A memory-augmented LLM gateway that maintains persistent, semantically-searchable conversation context across multi-turn interactions, powered entirely by **Alibaba Cloud DashScope (Qwen models)**.

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![Qwen Cloud](https://img.shields.io/badge/Qwen-DashScope-orange)](https://dashscope-intl.aliyuncs.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 🏗️ Architecture

```mermaid
graph TB
    subgraph Client
        C[Client App]
    end

    subgraph "MemoryAgent Gateway"
        A[Auth<br/>JWT + API Key]
        RL[Rate Limiter<br/>Sliding Window]
        PII[PII Scanner<br/>Detect & Mask]
        INJ[Injection Detector<br/>Risk Scoring]
        SC[Semantic Cache<br/>sentence-transformers]
        MM[Memory Manager<br/>Turn History + Summarization]
        VS[Vector Memory Store<br/>Semantic Search + Decay]
        RT[Smart Router<br/>6-dimension scoring]
    end

    subgraph "Alibaba Cloud"
        QW[Qwen Cloud<br/>DashScope API]
        ACR[Container Registry<br/>ACR]
        ECS[ECS / ACK<br/>Deployment]
    end

    subgraph "Storage"
        SQL[(SQLite<br/>Persistent Memory)]
    end

    C -->|POST /v1/chat/completions| A
    A --> RL --> PII --> INJ
    INJ -->|Cache Miss| SC
    SC -->|Cache Hit| C
    SC -->|Cache Miss| MM
    MM <-->|Semantic Search| VS
    VS <--> SQL
    MM --> RT
    RT -->|Qwen API Call| QW
    QW --> RT
    RT -->|Store Response| MM
    RT --> C

    style QW fill:#ff6b00,stroke:#333,color:#fff
    style ACR fill:#ff6b00,stroke:#333,color:#fff
    style ECS fill:#ff6b00,stroke:#333,color:#fff
    style VS fill:#4caf50,stroke:#333,color:#fff
    style SQL fill:#4caf50,stroke:#333,color:#fff
```

## 🎯 What Problem Does This Solve?

LLMs are **stateless** — every API call starts from scratch. MemoryAgent gives Qwen models **persistent, intelligent memory**:

- **Cross-session recall**: Remembers user preferences, facts, and context across conversations
- **Semantic search**: Finds relevant past memories using vector embeddings, not just keyword matching
- **Automatic forgetting**: Uses Ebbinghaus-style decay curves to prioritize important, recent memories
- **Preference extraction**: Automatically detects and stores user preferences from natural conversation

## ✨ Key Features

### 🧠 Vector Memory System

- **Semantic embeddings** via `sentence-transformers` (all-MiniLM-L6-v2)
- **Cosine similarity** retrieval with importance-weighted decay scoring
- **Ebbinghaus forgetting curve** — memories decay over time, important ones persist
- **SQLite persistence** — memories survive server restarts
- **Automatic preference extraction** from conversation signals
- **Tag-based categorization** (preference, personal, technical, question, task)

### 🚦 Intelligent Model Routing

- **6-dimension scoring**: cost, quality, latency, availability, budget, priority
- **Per-category quality weights** for 9 task categories across all 6 Qwen models
- **Automatic fallback chain** — if qwen-max fails, try qwen-plus, then qwen-turbo
- **Budget-aware** — routes to cheaper models when budget is low

### 🔒 Security Layers

- **PII detection & masking** — emails, phones, SSNs, credit cards (regex + optional Presidio)
- **Prompt injection defense** — pattern-based risk scoring with configurable thresholds
- **JWT + API key authentication** with per-user budgets and rate limits
- **Sliding-window rate limiting** per user

### ⚡ Performance

- **Semantic cache** — reuses responses for semantically similar prompts
- **Auto-summarization** — compresses long conversations to stay within context limits
- **JSON-lines structured logging** with request tracing

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- [Alibaba Cloud DashScope API key](https://bailian.console.aliyun.com/)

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

### 4. Test Memory

```bash
# First message — introduce yourself
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-memory-agent" \
  -d '{
    "messages": [{"role": "user", "content": "Hello! My name is Alice and I prefer short answers."}],
    "session_id": "demo-session"
  }'

# Follow-up — MemoryAgent remembers Alice AND her preference!
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-memory-agent" \
  -d '{
    "messages": [{"role": "user", "content": "What is my name and how do I like answers?"}],
    "session_id": "demo-session"
  }'
```

## ☁️ Alibaba Cloud Deployment

MemoryAgent is designed for deployment on **Alibaba Cloud** infrastructure:

| Service                      | Usage                                    | Proof                                                                                    |
| ---------------------------- | ---------------------------------------- | ---------------------------------------------------------------------------------------- |
| **DashScope API**            | Primary LLM provider — all 6 Qwen models | [`memory_agent/providers/qwen_provider.py`](memory_agent/providers/qwen_provider.py)     |
| **Container Registry (ACR)** | Docker image hosting                     | [`Dockerfile`](Dockerfile)                                                               |
| **ECS / ACK**                | Compute hosting                          | [`docker-compose.yml`](docker-compose.yml), [`k8s/deployment.yaml`](k8s/deployment.yaml) |

### Docker Deployment

```bash
# Build
docker build -t memory-agent:latest .

# Push to Alibaba Cloud ACR
docker tag memory-agent:latest registry-intl.ap-southeast-1.aliyuncs.com/<namespace>/memory-agent:latest
docker push registry-intl.ap-southeast-1.aliyuncs.com/<namespace>/memory-agent:latest

# Deploy on ECS
scp docker-compose.yml root@<ecs-ip>:~/ && ssh root@<ecs-ip> 'DASHSCOPE_API_KEY=<key> docker compose up -d'
```

### Kubernetes (ACK) Deployment

```bash
kubectl create secret generic memory-agent-secrets --from-literal=daschope-api-key=<your-key>
kubectl apply -f k8s/deployment.yaml
```

## 📡 API Endpoints

| Method   | Path                     | Description                        |
| -------- | ------------------------ | ---------------------------------- |
| `POST`   | `/v1/chat/completions`   | OpenAI-compatible chat with memory |
| `GET`    | `/health`                | Health check                       |
| `GET`    | `/sessions/{session_id}` | Get session history + memory stats |
| `DELETE` | `/sessions/{session_id}` | Clear session memory               |

## 🤖 Qwen Cloud Models

| Model                  | Input $/1M | Output $/1M | Best For                           |
| ---------------------- | ---------- | ----------- | ---------------------------------- |
| `qwen-max`             | $2.00      | $6.00       | Complex reasoning, code generation |
| `qwen-plus`            | $0.80      | $2.00       | Balanced quality/cost              |
| `qwen-turbo`           | $0.30      | $0.60       | High throughput, simple tasks      |
| `qwen2.5-72b-instruct` | ~$1.20     | ~$3.60      | Open-weight flagship               |
| `qwen2.5-32b-instruct` | ~$0.60     | ~$1.80      | Mid-tier open-weight               |
| `qwen2.5-7b-instruct`  | ~$0.15     | ~$0.45      | Lightweight, fast                  |

## 📁 Project Structure

```
memory_agent/
├── server.py              # FastAPI server with lifespan management
├── config.py              # Configuration from env vars
├── providers/
│   ├── qwen_provider.py   # Qwen Cloud DashScope integration
│   └── registry.py        # Lazy provider instantiation
├── routing/
│   ├── scorer.py          # 6-dimension model scoring
│   └── engine.py          # Decision engine with fallback
├── memory/
│   ├── manager.py         # Conversation memory + summarization
│   └── vector_store.py    # Vector-based semantic memory store
├── cache/
│   └── semantic_cache.py  # Semantic response caching
├── security/
│   ├── pii_scanner.py     # PII detection & masking
│   └── injection_detector.py  # Prompt injection defense
├── middleware/
│   ├── auth.py            # JWT + API key authentication
│   ├── rate_limiter.py    # Sliding-window rate limiting
│   └── logging.py         # Structured JSON-lines logging
├── k8s/                   # Kubernetes deployment manifests
├── Dockerfile             # Alibaba Cloud ACR-ready container
├── docker-compose.yml     # ECS deployment
└── requirements.txt       # Python dependencies
```

## 🧪 Running Tests

```bash
python -m pytest tests/ -v
```

## 📄 License

MIT — see [LICENSE](LICENSE)

---

<p align="center">
  <b>Built for the Global AI Hackathon with Qwen Cloud — Track 1: MemoryAgent</b><br>
  <sub>Powered by Alibaba Cloud DashScope • Qwen Max/Plus/Turbo • sentence-transformers</sub>
</p>
