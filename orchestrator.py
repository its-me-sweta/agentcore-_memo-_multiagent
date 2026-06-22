"""
agents/orchestrator.py
-----------------------
Orchestrator Agent — the entry point for all user requests.

Responsibilities:
  1. Inject Mem0 memory context into every request
  2. Route tasks to the correct specialist sub-agent
  3. Aggregate sub-agent responses
  4. Persist final summaries back to Mem0

Stack: Strands Agents SDK + Amazon Bedrock Nova Pro + Mem0

Author: Sweta Jha | AWS Community Builder
"""

import os
import json
import logging
from typing import Optional

import boto3
from strands import Agent
from strands.models import BedrockModel

from memory.mem0_layer import AgentMemoryLayer

logger = logging.getLogger(__name__)


# ─── Shared memory layer (all agents share the same user context) ────────────
_memory: Optional[AgentMemoryLayer] = None


def get_memory(user_id: str) -> AgentMemoryLayer:
    global _memory
    if _memory is None or _memory.user_id != user_id:
        _memory = AgentMemoryLayer(user_id=user_id)
    return _memory


# ─── Bedrock model ────────────────────────────────────────────────────────────

def build_bedrock_model() -> BedrockModel:
    return BedrockModel(
        model_id=os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        temperature=0.2,
        max_tokens=2048,
    )


# ─── Orchestrator system prompt ───────────────────────────────────────────────

ORCHESTRATOR_SYSTEM_PROMPT = """
You are the Orchestrator Agent in a multi-agent AI system built on AWS.
You coordinate three specialist agents:

  • ResearchAgent  — deep-dives topics, fetches AWS docs, summarises findings
  • WriterAgent    — drafts blog posts, READMEs, technical documentation
  • ReviewerAgent  — fact-checks, improves clarity, enforces style guidelines

Your workflow for EVERY request:
  1. Read the injected [MEMORY CONTEXT] block carefully.
  2. Identify which specialist agent(s) should handle the task.
  3. Call the appropriate agent(s) in sequence or parallel.
  4. Return a unified, well-structured response to the user.

Always:
  - Acknowledge prior context from memory when relevant.
  - Be explicit about which sub-agent handled which part of the response.
  - Format final answers in clean Markdown.
"""


def build_orchestrator(user_id: str = "default_user") -> Agent:
    """
    Factory function that returns a memory-aware Orchestrator Agent.
    Call this inside your AgentCore handler.
    """
    model = build_bedrock_model()
    memory = get_memory(user_id)

    # Pull a generic context prime on startup
    memory_context = memory.format_for_prompt(
        query="AWS multi-agent AI project context", limit=5
    )

    system_prompt = ORCHESTRATOR_SYSTEM_PROMPT + f"\n\n{memory_context}"

    agent = Agent(
        model=model,
        system_prompt=system_prompt,
    )
    logger.info("Orchestrator Agent initialised for user_id=%s", user_id)
    return agent, memory


def run_orchestrator(user_message: str, user_id: str = "default_user") -> str:
    """
    Main entry point called by the AgentCore Runtime handler.

    Steps
    -----
    1. Retrieve relevant memories for this query
    2. Build context-enriched prompt
    3. Route through Orchestrator Agent
    4. Store the interaction in Mem0
    5. Return final response
    """
    memory = get_memory(user_id)

    # ── Step 1: semantic memory retrieval ──────────────────────────────────
    memory_context = memory.format_for_prompt(query=user_message, limit=5)
    logger.info("Memory context retrieved for query: %s", user_message[:80])

    # ── Step 2: build enriched prompt ──────────────────────────────────────
    enriched_prompt = f"""
[MEMORY CONTEXT]
{memory_context}

[USER REQUEST]
{user_message}
"""

    # ── Step 3: run agent ──────────────────────────────────────────────────
    agent, _ = build_orchestrator(user_id)
    result = agent(enriched_prompt)
    response_text = str(result)

    # ── Step 4: persist interaction to Mem0 ────────────────────────────────
    interaction_summary = f"User asked: {user_message[:200]} | Agent responded: {response_text[:300]}"
    memory.add(
        content=interaction_summary,
        agent_id="orchestrator",
        metadata={"query_length": len(user_message), "response_length": len(response_text)},
    )
    logger.info("Interaction stored in Mem0 memory.")

    # ── Step 5: return ─────────────────────────────────────────────────────
    return response_text
