"""
agentcore_handler.py
---------------------
Amazon Bedrock AgentCore Runtime — entry point handler.

AgentCore Runtime calls this module's `handler()` function for every
incoming request. The handler:
  1. Parses the AgentCore event envelope
  2. Routes to the Orchestrator Agent (memory-aware)
  3. Returns a well-formed AgentCore response

Deploy this as a container image to AgentCore Runtime using:
  aws bedrock-agent-runtime create-agent ...

Local test:
  python agentcore_handler.py

Author: Sweta Jha | AWS Community Builder
"""

import json
import logging
import os
import sys
import traceback
from typing import Any

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Import agents ──────────────────────────────────────────────────────────────
from agents.orchestrator import run_orchestrator
from agents.research_agent import run_research
from agents.writer_reviewer_agents import run_writer, run_reviewer
from memory.mem0_layer import AgentMemoryLayer


# ─── Event Parser ─────────────────────────────────────────────────────────────

def parse_event(event: dict) -> tuple[str, str, str]:
    """
    Extract user_message, user_id, and task_type from the AgentCore event.

    AgentCore wraps requests in an envelope like:
    {
        "inputText": "...",
        "sessionId": "...",
        "sessionAttributes": { "userId": "...", "taskType": "..." }
    }
    """
    user_message = event.get("inputText", event.get("message", ""))
    session_attrs = event.get("sessionAttributes", {})
    user_id = session_attrs.get("userId", os.getenv("MEM0_USER_ID", "default_user"))
    task_type = session_attrs.get("taskType", "orchestrate")  # orchestrate | research | write | review
    return user_message, user_id, task_type


# ─── Main Handler ─────────────────────────────────────────────────────────────

def handler(event: dict, context: Any = None) -> dict:
    """
    AgentCore Runtime entry point.

    Routing logic (via sessionAttributes.taskType):
      "orchestrate" → full multi-agent pipeline (default)
      "research"    → ResearchAgent only
      "write"       → WriterAgent only
      "review"      → ReviewerAgent only
      "memory"      → memory health check
    """
    logger.info("AgentCore event received: %s", json.dumps(event, default=str)[:500])

    try:
        user_message, user_id, task_type = parse_event(event)

        if not user_message:
            return _error_response("inputText is required")

        memory = AgentMemoryLayer(user_id=user_id)

        # ── Route to appropriate agent ─────────────────────────────────
        if task_type == "research":
            response_text = run_research(user_message, memory)

        elif task_type == "write":
            response_text = run_writer(user_message, memory)

        elif task_type == "review":
            response_text = run_reviewer(user_message, memory)

        elif task_type == "memory":
            health = memory.health()
            response_text = json.dumps(health, indent=2)

        else:
            # Default: full orchestrated multi-agent pipeline
            response_text = run_orchestrator(user_message, user_id=user_id)

        logger.info("Response generated | task_type=%s | length=%d", task_type, len(response_text))
        return _success_response(response_text, user_id, task_type)

    except Exception as exc:
        logger.error("Handler error: %s\n%s", exc, traceback.format_exc())
        return _error_response(str(exc))


# ─── Response Builders ────────────────────────────────────────────────────────

def _success_response(text: str, user_id: str, task_type: str) -> dict:
    return {
        "statusCode": 200,
        "body": json.dumps({
            "response": text,
            "metadata": {
                "user_id": user_id,
                "task_type": task_type,
                "memory_backend": "Mem0 + FAISS + Bedrock Titan Embed",
                "model": os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
            },
        }),
    }


def _error_response(message: str) -> dict:
    return {
        "statusCode": 500,
        "body": json.dumps({"error": message}),
    }


# ─── Local Dev Runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "═" * 60)
    print("  AgentCore Memory + Mem0 Multi-Agent System")
    print("  Local Development Mode")
    print("═" * 60 + "\n")

    test_events = [
        {
            "inputText": "What is AgentCore Memory and how does it integrate with Mem0?",
            "sessionId": "local-session-001",
            "sessionAttributes": {
                "userId": "sweta_jha",
                "taskType": "orchestrate",
            },
        },
        {
            "inputText": "Research the Strands Agents SDK and its key features for AWS builders.",
            "sessionId": "local-session-002",
            "sessionAttributes": {
                "userId": "sweta_jha",
                "taskType": "research",
            },
        },
        {
            "inputText": "Write a short intro section for a blog post on AgentCore + Mem0 integration.",
            "sessionId": "local-session-003",
            "sessionAttributes": {
                "userId": "sweta_jha",
                "taskType": "write",
            },
        },
    ]

    for i, event in enumerate(test_events, 1):
        print(f"\n{'─'*50}")
        print(f"Test {i}: {event['sessionAttributes']['taskType'].upper()}")
        print(f"Input: {event['inputText'][:80]}...")
        print("─" * 50)

        result = handler(event)
        body = json.loads(result["body"])

        if "response" in body:
            print(body["response"][:600])
            print("...[truncated]" if len(body["response"]) > 600 else "")
        else:
            print("Error:", body.get("error"))

        print()
