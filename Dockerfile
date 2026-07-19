# =============================================================================
# MemoryAgent — Dockerfile for Alibaba Cloud Deployment
# =============================================================================
# This Dockerfile demonstrates Alibaba Cloud deployment readiness:
# - Uses Alibaba Cloud Container Registry (ACR) compatible image naming
# - Connects to Alibaba Cloud DashScope API (Qwen models)
# - Ready for Alibaba Cloud ECS, ACK (Kubernetes), or Serverless App Engine
#
# Build & Push to Alibaba Cloud Container Registry (ACR):
#   docker build -t memory-agent:latest .
#   docker tag memory-agent:latest registry-intl.<region>.aliyuncs.com/<namespace>/memory-agent:latest
#   docker push registry-intl.<region>.aliyuncs.com/<namespace>/memory-agent:latest
#
# Deploy on Alibaba Cloud ECS:
#   scp docker-compose.yml root@<ecs-ip>:~/ && ssh root@<ecs-ip> 'docker compose up -d'
#
# Deploy on Alibaba Cloud ACK (Kubernetes):
#   kubectl apply -f k8s/deployment.yaml
# =============================================================================

FROM python:3.12-slim

LABEL maintainer="MemoryAgent Team"
LABEL description="Qwen Cloud powered memory-augmented LLM gateway — Track 1 Hackathon"
LABEL alibaba.cloud.service="DashScope API, ACR, ECS/ACK"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

# Create data directory for persistent memory
RUN mkdir -p /app/data

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expose port
EXPOSE 8000

# Run the MemoryAgent server
CMD ["python", "-m", "uvicorn", "memory_agent.server:app", "--host", "0.0.0.0", "--port", "8000"]
