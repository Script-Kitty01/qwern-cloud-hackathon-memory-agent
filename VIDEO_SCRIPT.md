# 🎬 Demo Video Script — MemoryAgent (Track 1)

> **Target length**: 2:45 - 3:00 minutes  
> **Record with**: OBS Studio (free), ScreenPal, or Loom  
> **Upload to**: YouTube (unlisted or public)

---

## Setup Before Recording

1. Open VS Code with the project
2. Open a terminal (PowerShell) in `qwern-submission/`
3. Have `python run.py` ready to execute
4. Have a second terminal ready for curl commands
5. Close all other apps, notifications off

---

## Script

### [0:00-0:25] INTRO — The Problem

**Show**: README.md in VS Code, scroll to the architecture diagram

**Say**:  
"Hi, I'm submitting MemoryAgent for Track 1 of the Global AI Hackathon with Qwen Cloud.

LLMs are stateless — every API call starts from scratch. They don't remember your name, your preferences, or anything you told them five minutes ago. MemoryAgent fixes this by giving Qwen models persistent, intelligent memory across sessions."

---

### [0:25-0:50] STARTUP — Show it running

**Show**: Terminal — run `python run.py`

**Say**:  
"Let me start the server. MemoryAgent is built on FastAPI and connects to Alibaba Cloud DashScope for all Qwen model inference. The server starts in under 2 seconds."

**Wait for**: `Uvicorn running on http://0.0.0.0:8000`

---

### [0:50-1:40] DEMO — Cross-session memory

**Show**: Second terminal — run curl commands

**Command 1**:

```bash
curl -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -H "X-API-Key: dev-key-memory-agent" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello! My name is Alice and I prefer short answers.\"}],\"session_id\":\"demo\"}" | python -m json.tool
```

**Say**:  
"I'll send a first message introducing myself as Alice and saying I prefer short answers. MemoryAgent stores this in its vector memory store with semantic embeddings."

**Command 2**:

```bash
curl -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -H "X-API-Key: dev-key-memory-agent" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"What is my name and how do I like answers?\"}],\"session_id\":\"demo\"}" | python -m json.tool
```

**Say**:  
"Now in a follow-up message, I ask what my name is and how I like answers. Notice — MemoryAgent remembers my name is Alice and that I prefer short answers. This is cross-turn memory, not just chat history."

---

### [1:40-2:10] ARCHITECTURE — How it works

**Show**: Scroll through the Mermaid architecture diagram in README

**Say**:  
"Here's how it works under the hood. Every request goes through authentication, rate limiting, PII scanning, and injection detection. Then the Memory Manager retrieves relevant past memories using semantic search with sentence-transformers embeddings. The Smart Router scores all 6 Qwen models across cost, quality, latency, and budget — then picks the best one. All memories persist in SQLite with Ebbinghaus-style decay curves so important memories stick around and trivial ones fade."

---

### [2:10-2:35] TESTS — Proof it works

**Show**: Terminal — run `python -m pytest tests/ -v`

**Say**:  
"The project includes 26 passing tests covering the vector memory store, model routing, and memory decay scoring. Everything is tested and verified."

---

### [2:35-3:00] DEPLOYMENT + CLOSE

**Show**: Dockerfile and k8s/deployment.yaml

**Say**:  
"MemoryAgent is production-ready with Docker and Kubernetes manifests for Alibaba Cloud ACR, ECS, and ACK deployment. The entire backend runs on Alibaba Cloud DashScope API.

Thank you for watching — the repo link is in the description. Built for Track 1: MemoryAgent."

---

## After Recording

1. Upload to YouTube as "Unlisted" or "Public"
2. Title: `MemoryAgent — Qwen Cloud Hackathon Track 1 Demo`
3. Description: Link to `https://github.com/Script-Kitty01/qwern-cloud-hackathon-memory-agent`
4. Copy the YouTube URL for Devpost submission
