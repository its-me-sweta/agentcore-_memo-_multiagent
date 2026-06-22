# ─── AgentCore Runtime Container ──────────────────────────────────────────────
# Multi-stage build for a lean production image deployable on
# Amazon Bedrock AgentCore Runtime.
#
# Build:  docker build -t agentcore-mem0-agent .
# Run:    docker run -p 8080:8080 --env-file .env agentcore-mem0-agent
# ──────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim AS builder

WORKDIR /build

# Install build deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ─── Production image ─────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY . .

# Create memory store directory (FAISS persists here)
RUN mkdir -p /app/memory_store

# AgentCore Runtime expects the container to expose port 8080
EXPOSE 8080

# Health check for AgentCore Runtime ALB
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

# Non-root user for security
RUN useradd -m -u 1000 agentuser && chown -R agentuser:agentuser /app
USER agentuser

# Start FastAPI server (AgentCore Runtime routes traffic to port 8080)
CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
