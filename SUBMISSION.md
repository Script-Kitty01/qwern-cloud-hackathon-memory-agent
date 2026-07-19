# MemoryAgent — Devpost Submission

> **Track**: Track 1 — MemoryAgent  
> **Hackathon**: Global AI Hackathon with Qwen Cloud  
> **Team**: Script-Kitty01  
> **Repo**: https://github.com/Script-Kitty01/qwern-cloud-hackathon-memory-agent

---

## 🎯 Problem Statement

LLMs are fundamentally **stateless**. Every API call starts from a blank slate — they don't remember your name, your preferences, your project context, or anything you told them five minutes ago. Existing solutions either dump everything into a giant context window (expensive and slow) or use naive keyword search (misses semantic connections). Developers building AI applications need **intelligent, persistent memory** that works across sessions without ballooning costs.

---

## 💡 Solution: MemoryAgent

MemoryAgent is a **drop-in OpenAI-compatible API server** that gives Qwen models persistent, semantic memory. It wraps the Alibaba Cloud DashScope API and adds:

- **Semantic Memory Store** — sentence-transformers embeddings (384-dim) with cosine similarity search
- **Ebbinghaus Forgetting Curves** — memories decay naturally over time; important ones are reinforced, trivial ones fade
- **Smart Model Router** — scores all 6 Qwen models (qwen-max, qwen-plus, qwen-turbo, qwen2.5-72b/32b/7b-instruct) across cost, quality, latency, and budget to pick the optimal model per request
- **Drop-in Compatibility** — `/v1/chat/completions` endpoint works with any OpenAI SDK client

---

## 🏗️ Architecture

```
Client (OpenAI SDK) → FastAPI Server → Auth/RateLimit/PII/Injection
                                         ↓
                                    Memory Manager
                                         ↓
                              ┌──────────┴──────────┐
                              ↓                      ↓
                      Vector Memory Store      Smart Router
                      (sentence-transformers   (scores 6 Qwen models)
                       + SQLite + Ebbinghaus)        ↓
                                              DashScope API
                                              (Alibaba Cloud)
```

---

## 🔑 Key Features

| Feature               | Description                                                 |
| --------------------- | ----------------------------------------------------------- |
| **Semantic Search**   | 384-dim embeddings via all-MiniLM-L6-v2, cosine similarity  |
| **Memory Decay**      | Ebbinghaus curve — memories fade unless reinforced          |
| **Smart Routing**     | Auto-selects best Qwen model by cost/quality/latency/budget |
| **PII Detection**     | Scans user input for emails, phones, SSNs, credit cards     |
| **Injection Guard**   | Blocks prompt injection attempts                            |
| **Rate Limiting**     | Token-bucket per-session rate limiting                      |
| **JWT Auth**          | Bearer token + API key authentication                       |
| **OpenAI Compatible** | Drop-in replacement for any OpenAI SDK client               |
| **Docker + K8s**      | Production-ready with ACR/ECS/ACK manifests                 |

---

## ☁️ Alibaba Cloud Integration

MemoryAgent uses **Alibaba Cloud DashScope API** as its sole inference backend:

- **Endpoint**: `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`
- **Models**: qwen-max, qwen-plus, qwen-turbo, qwen2.5-72b/32b/7b-instruct
- **Deployment**: Docker images for Alibaba Cloud ACR, Kubernetes manifests for ACK, docker-compose for ECS

---

## 🧪 Testing

26 passing tests across:

- **Vector Memory Store** (18 tests): add, search, decay, forget, persistence, similarity
- **Model Routing** (8 tests): cost scoring, quality scoring, budget enforcement, model selection

---

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/Script-Kitty01/qwern-cloud-hackathon-memory-agent
cd qwern-cloud-hackathon-memory-agent

# Set API key
echo "DASHSCOPE_API_KEY=your-key" > .env

# Run
pip install -r requirements.txt
python run.py

# Use with any OpenAI client
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-memory-agent" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"session_id":"my-session"}'
```

---

## 🏆 Why MemoryAgent Wins

1. **Solves a real problem** — Every LLM app needs memory; MemoryAgent makes it plug-and-play
2. **Deep Qwen Cloud integration** — Uses DashScope API exclusively, with smart routing across all 6 models
3. **Production-ready** — Docker, Kubernetes, rate limiting, auth, PII scanning, injection protection
4. **Research-backed** — Ebbinghaus forgetting curves for psychologically-plausible memory decay
5. **Developer-first** — Drop-in OpenAI SDK compatibility means zero code changes to adopt
