"""
agents/research_agent.py
-------------------------
ResearchAgent — specialist for information retrieval and synthesis.

Tools available:
  • search_aws_docs  → searches AWS documentation via web fetch simulation
  • summarise_topic  → condenses long texts into structured bullet summaries
  • extract_keywords → pulls key AWS service names and technical terms

Author: Sweta Jha | AWS Community Builder
"""

import os
import logging
from typing import Any

from strands import Agent, tool
from strands.models import BedrockModel

from memory.mem0_layer import AgentMemoryLayer

logger = logging.getLogger(__name__)


# ─── Tools ────────────────────────────────────────────────────────────────────

@tool
def search_aws_docs(service_name: str, topic: str) -> str:
    """
    Simulates searching AWS documentation for a given service and topic.
    In production, swap this body for a real AWS Docs API call or
    Knowledge Base / RAG retrieval via Amazon Bedrock.

    Args:
        service_name: AWS service (e.g. 'AgentCore', 'Bedrock', 'Lambda')
        topic: specific feature or concept to look up

    Returns:
        Structured summary of relevant documentation
    """
    logger.info("Searching AWS docs | service=%s topic=%s", service_name, topic)

    # ── Placeholder: replace with real RAG / KB retrieval ─────────────
    doc_snippets = {
        "AgentCore": {
            "runtime": (
                "Amazon Bedrock AgentCore Runtime provides a managed container "
                "environment for deploying AI agents. It handles scaling, health "
                "checks, OAuth 2.0 authentication, and session management so you "
                "can focus on agent logic rather than infrastructure."
            ),
            "memory": (
                "AgentCore Memory is a fully managed service that stores and "
                "retrieves agent memories using semantic search. It integrates "
                "natively with Mem0 and supports FAISS / OpenSearch backends."
            ),
        },
        "Bedrock": {
            "nova pro": (
                "Amazon Nova Pro is a highly capable multimodal model with an "
                "industry-leading price-performance ratio, available via the "
                "Amazon Bedrock Converse and InvokeModel APIs."
            ),
        },
    }

    result = (
        doc_snippets.get(service_name, {}).get(
            topic.lower(),
            f"Documentation for {service_name} → {topic} not cached locally. "
            "Please query AWS docs directly at https://docs.aws.amazon.com.",
        )
    )
    return result


@tool
def summarise_topic(text: str, max_bullets: int = 5) -> str:
    """
    Condenses a block of text into structured bullet-point summary.

    Args:
        text: raw text to summarise
        max_bullets: maximum number of key points to extract

    Returns:
        Markdown bullet list
    """
    # This tool's body runs locally; the LLM within the agent does the condensing.
    # We simply pass the instruction through — Strands handles the LLM call.
    return (
        f"Please summarise the following in at most {max_bullets} bullet points:\n\n{text}"
    )


@tool
def extract_keywords(text: str) -> list[str]:
    """
    Extracts AWS service names and key technical terms from text.

    Args:
        text: source text

    Returns:
        List of keyword strings
    """
    # Simple heuristic extraction — in prod use NLP / NER
    aws_services = [
        "AgentCore", "Bedrock", "Lambda", "S3", "DynamoDB",
        "OpenSearch", "SageMaker", "IAM", "CloudWatch", "ECS",
        "Strands", "Mem0", "FAISS", "Nova Pro",
    ]
    found = [svc for svc in aws_services if svc.lower() in text.lower()]
    return found if found else ["No recognised AWS services detected"]


# ─── Agent factory ────────────────────────────────────────────────────────────

RESEARCH_SYSTEM_PROMPT = """
You are the ResearchAgent in a multi-agent AWS AI system.

Your expertise:
  - AWS services: AgentCore, Bedrock, Lambda, DynamoDB, S3, OpenSearch
  - Agentic AI patterns: RAG, ReAct, multi-agent orchestration
  - Technical writing prep: structuring findings for blog posts and docs

When given a research task:
  1. Use search_aws_docs to pull relevant documentation.
  2. Use extract_keywords to identify key AWS services mentioned.
  3. Use summarise_topic to condense findings into a clean format.
  4. Return a structured Markdown report with ## headings.

Always cite which AWS service or documentation section supports each claim.
"""


def build_research_agent(memory: AgentMemoryLayer, query: str) -> Agent:
    model = BedrockModel(
        model_id=os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        temperature=0.1,
        max_tokens=2048,
    )

    # Inject memory context specific to this research query
    memory_ctx = memory.format_for_prompt(query=query, limit=3)
    system_prompt = RESEARCH_SYSTEM_PROMPT + f"\n\n## Prior Research Context\n{memory_ctx}"

    agent = Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[search_aws_docs, summarise_topic, extract_keywords],
    )
    return agent


def run_research(query: str, memory: AgentMemoryLayer) -> str:
    """Run the ResearchAgent and persist findings to Mem0."""
    agent = build_research_agent(memory, query)
    result = agent(query)
    response = str(result)

    # Persist research findings
    memory.add(
        content=f"Research findings for '{query[:150]}': {response[:400]}",
        agent_id="research_agent",
    )
    return response
