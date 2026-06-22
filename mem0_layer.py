"""
memory/mem0_layer.py
--------------------
Mem0 Memory Layer integrated with Amazon Bedrock embeddings.
Used by all agents in the multi-agent system for persistent,
cross-session memory retrieval and storage.

Author: Sweta Jha | AWS Community Builder
Blog: AgentCore Memory + Mem0 Integration for Multi-Agent AI
"""

import os
import json
import logging
from typing import Optional
from datetime import datetime

import boto3
from mem0 import Memory
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def build_mem0_config() -> dict:
    """
    Build Mem0 configuration using Amazon Bedrock for both
    LLM inference and embeddings — no OpenAI dependency needed.
    """
    aws_region = os.getenv("AWS_REGION", "us-east-1")

    return {
        # ── LLM: Amazon Bedrock (Nova Pro) ──────────────────────────────
        "llm": {
            "provider": "aws_bedrock",
            "config": {
                "model": os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
                "aws_region": aws_region,
                "temperature": 0.1,
                "max_tokens": 1500,
            },
        },
        # ── Embedder: Amazon Titan Embed ────────────────────────────────
        "embedder": {
            "provider": "aws_bedrock",
            "config": {
                "model": os.getenv(
                    "BEDROCK_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"
                ),
                "aws_region": aws_region,
                "embedding_dims": 1024,
            },
        },
        # ── Vector Store: FAISS (local, no extra infra) ─────────────────
        "vector_store": {
            "provider": "faiss",
            "config": {
                "embedding_model_dims": 1024,
                "path": "./memory_store",          # persists to disk
            },
        },
        # ── History DB: SQLite (swap to RDS for prod) ───────────────────
        "history_db_path": "./memory_store/mem0_history.db",
        "version": "v1.1",
    }


class AgentMemoryLayer:
    """
    Wrapper around Mem0 Memory that provides:
      - add()    → store a user/agent interaction
      - search() → semantic retrieval of relevant past context
      - get_all()→ full memory dump for a user
      - delete() → remove a specific memory by ID
      - health() → simple health check for AgentCore probes
    """

    def __init__(self, user_id: Optional[str] = None):
        self.user_id = user_id or os.getenv("MEM0_USER_ID", "default_user")
        config = build_mem0_config()

        logger.info("Initialising Mem0 with Bedrock backend …")
        self.memory = Memory.from_config(config)
        logger.info("Mem0 Memory Layer ready ✓")

    # ────────────────────────────────────────────────────────────────────
    # WRITE
    # ────────────────────────────────────────────────────────────────────

    def add(
        self,
        content: str,
        agent_id: str = "orchestrator",
        metadata: Optional[dict] = None,
    ) -> dict:
        """
        Store a new memory entry.

        Parameters
        ----------
        content   : natural-language string to remember
        agent_id  : which agent generated this memory
        metadata  : arbitrary key-value pairs stored alongside
        """
        meta = {
            "agent_id": agent_id,
            "timestamp": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }
        result = self.memory.add(
            messages=content,
            user_id=self.user_id,
            metadata=meta,
        )
        logger.debug("Memory added | agent=%s | result=%s", agent_id, result)
        return result

    # ────────────────────────────────────────────────────────────────────
    # READ
    # ────────────────────────────────────────────────────────────────────

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """
        Semantic search over stored memories.

        Returns a ranked list of the most relevant past interactions.
        """
        results = self.memory.search(
            query=query,
            user_id=self.user_id,
            limit=limit,
        )
        memories = results.get("results", [])
        logger.debug("Memory search | query='%s' | hits=%d", query, len(memories))
        return memories

    def get_all(self) -> list[dict]:
        """Return every memory stored for this user."""
        result = self.memory.get_all(user_id=self.user_id)
        return result.get("results", [])

    def format_for_prompt(self, query: str, limit: int = 5) -> str:
        """
        Retrieve relevant memories and format them as a prompt-ready
        context block that agents can inject into their system prompt.
        """
        memories = self.search(query, limit=limit)
        if not memories:
            return "No relevant past context found."

        lines = ["## Relevant Memory Context\n"]
        for i, mem in enumerate(memories, 1):
            score = mem.get("score", 0)
            text = mem.get("memory", "")
            agent = mem.get("metadata", {}).get("agent_id", "unknown")
            lines.append(f"{i}. [{agent}] (relevance: {score:.2f}) {text}")

        return "\n".join(lines)

    # ────────────────────────────────────────────────────────────────────
    # DELETE
    # ────────────────────────────────────────────────────────────────────

    def delete(self, memory_id: str) -> bool:
        """Remove a specific memory by its ID."""
        self.memory.delete(memory_id=memory_id, user_id=self.user_id)
        return True

    def delete_all(self) -> bool:
        """Wipe all memories for this user (use with care in prod)."""
        self.memory.delete_all(user_id=self.user_id)
        logger.warning("All memories deleted for user: %s", self.user_id)
        return True

    # ────────────────────────────────────────────────────────────────────
    # HEALTH
    # ────────────────────────────────────────────────────────────────────

    def health(self) -> dict:
        """AgentCore / ALB health-check probe endpoint."""
        try:
            all_mems = self.get_all()
            return {
                "status": "healthy",
                "user_id": self.user_id,
                "total_memories": len(all_mems),
                "timestamp": datetime.utcnow().isoformat(),
            }
        except Exception as exc:
            logger.error("Memory health check failed: %s", exc)
            return {"status": "unhealthy", "error": str(exc)}
