"""
api_server.py
-------------
FastAPI wrapper around the AgentCore handler for local development
and integration testing. Mirrors the AgentCore Runtime HTTP interface.

Run: uvicorn api_server:app --reload --port 8080

Author: Sweta Jha | AWS Community Builder
"""

import json
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agentcore_handler import handler
from memory.mem0_layer import AgentMemoryLayer

logging.basicConfig(level="INFO")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AgentCore Memory + Mem0 Multi-Agent API",
    description=(
        "Multi-agent AI system using Strands Agents SDK, Amazon Bedrock Nova Pro, "
        "Mem0 persistent memory, and FAISS vector store — deployable on AgentCore Runtime."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response Models ────────────────────────────────────────────────

class AgentRequest(BaseModel):
    message: str
    user_id: Optional[str] = "default_user"
    task_type: Optional[str] = "orchestrate"  # orchestrate | research | write | review | memory


class AgentResponse(BaseModel):
    response: str
    metadata: dict


class MemoryEntry(BaseModel):
    content: str
    agent_id: Optional[str] = "user"


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """AgentCore Runtime health probe."""
    return {"status": "healthy", "service": "AgentCore-Mem0-MultiAgent"}


@app.post("/invoke", response_model=AgentResponse)
async def invoke_agent(request: AgentRequest):
    """
    Main agent invocation endpoint.
    Maps to AgentCore Runtime's /invoke route.
    """
    event = {
        "inputText": request.message,
        "sessionId": f"api-{request.user_id}",
        "sessionAttributes": {
            "userId": request.user_id,
            "taskType": request.task_type,
        },
    }
    result = handler(event)
    body = json.loads(result["body"])

    if result["statusCode"] != 200:
        raise HTTPException(status_code=500, detail=body.get("error", "Unknown error"))

    return AgentResponse(
        response=body["response"],
        metadata=body["metadata"],
    )


@app.get("/memory/{user_id}")
async def get_memories(user_id: str):
    """Return all stored memories for a user."""
    mem = AgentMemoryLayer(user_id=user_id)
    memories = mem.get_all()
    return {"user_id": user_id, "total": len(memories), "memories": memories}


@app.post("/memory/{user_id}")
async def add_memory(user_id: str, entry: MemoryEntry):
    """Manually add a memory entry (useful for seeding context)."""
    mem = AgentMemoryLayer(user_id=user_id)
    result = mem.add(content=entry.content, agent_id=entry.agent_id)
    return {"status": "added", "result": result}


@app.delete("/memory/{user_id}")
async def clear_memories(user_id: str):
    """Clear all memories for a user."""
    mem = AgentMemoryLayer(user_id=user_id)
    mem.delete_all()
    return {"status": "cleared", "user_id": user_id}


@app.get("/memory/{user_id}/search")
async def search_memories(user_id: str, q: str, limit: int = 5):
    """Semantic search over a user's memories."""
    mem = AgentMemoryLayer(user_id=user_id)
    results = mem.search(query=q, limit=limit)
    return {"query": q, "results": results}
