"""
agents/writer_agent.py  &  agents/reviewer_agent.py
------------------------------------------------------
WriterAgent  — drafts blog posts, READMEs, and technical docs
ReviewerAgent — reviews drafts for accuracy, clarity, and AWS style

Author: Sweta Jha | AWS Community Builder
"""

import os
import logging

from strands import Agent, tool
from strands.models import BedrockModel

from memory.mem0_layer import AgentMemoryLayer

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# WRITER AGENT
# ══════════════════════════════════════════════════════════════════════════════

WRITER_SYSTEM_PROMPT = """
You are the WriterAgent in a multi-agent AWS AI system.

Your role: transform research findings and technical specs into
compelling, developer-friendly blog posts and documentation.

Writing guidelines:
  - Target audience: AWS builders, ML practitioners, backend engineers
  - Tone: clear, direct, practical — no marketing fluff
  - Always include: Introduction, Architecture Diagram (ASCII), Code Snippets,
    Key Takeaways, and Next Steps sections
  - Use ## and ### headings generously for scannability
  - Include realistic, runnable Python or CLI code examples
  - Highlight AWS services used as **bold** on first mention
  - End every post with a "What's Next?" section pointing to AWS docs

When writing code blocks:
  - Always add comments explaining non-obvious lines
  - Show imports at the top of every snippet
  - Include error handling
"""


@tool
def format_code_block(code: str, language: str = "python") -> str:
    """
    Wraps code in a properly fenced Markdown code block.

    Args:
        code: source code string
        language: syntax highlighting language hint

    Returns:
        Markdown fenced code block
    """
    return f"```{language}\n{code}\n```"


@tool
def generate_section_outline(topic: str, num_sections: int = 6) -> str:
    """
    Generates a structured blog post outline for the given topic.

    Args:
        topic: blog post topic
        num_sections: number of main sections

    Returns:
        Numbered Markdown outline
    """
    sections = [
        "Introduction & Motivation",
        "Architecture Overview",
        "Prerequisites & Setup",
        "Step-by-Step Implementation",
        "Code Deep Dive",
        "Testing & Validation",
        "Deployment on AgentCore Runtime",
        "Key Takeaways",
        "What's Next?",
    ]
    selected = sections[:num_sections]
    outline = f"# Blog Outline: {topic}\n\n"
    outline += "\n".join(f"{i+1}. {s}" for i, s in enumerate(selected))
    return outline


def build_writer_agent(memory: AgentMemoryLayer, topic: str) -> Agent:
    model = BedrockModel(
        model_id=os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        temperature=0.4,   # slightly higher temp for creative writing
        max_tokens=4096,
    )
    memory_ctx = memory.format_for_prompt(query=topic, limit=3)
    system_prompt = WRITER_SYSTEM_PROMPT + f"\n\n## Relevant Past Posts & Context\n{memory_ctx}"

    agent = Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[format_code_block, generate_section_outline],
    )
    return agent


def run_writer(draft_brief: str, memory: AgentMemoryLayer) -> str:
    """Run WriterAgent and persist the draft summary to Mem0."""
    agent = build_writer_agent(memory, draft_brief)
    result = agent(draft_brief)
    response = str(result)

    memory.add(
        content=f"Blog draft written on: '{draft_brief[:150]}' — preview: {response[:400]}",
        agent_id="writer_agent",
    )
    return response


# ══════════════════════════════════════════════════════════════════════════════
# REVIEWER AGENT
# ══════════════════════════════════════════════════════════════════════════════

REVIEWER_SYSTEM_PROMPT = """
You are the ReviewerAgent in a multi-agent AWS AI system.

Your role: review technical blog drafts for:
  1. Technical Accuracy — are AWS service names, APIs, and features correct?
  2. Code Quality — are snippets runnable, properly commented, error-handled?
  3. Clarity — is the writing clear to an intermediate AWS builder?
  4. Completeness — does the post cover intro, arch, code, takeaways, next steps?
  5. SEO & Discoverability — are key terms used naturally in headings?

Output format:
  ## Review Summary
  - Overall rating: X/10
  - Strengths: ...
  - Issues Found: ...

  ## Suggested Edits
  (list each with original → revised)

  ## Final Verdict
  APPROVED / NEEDS REVISION
"""


@tool
def check_aws_accuracy(text: str) -> str:
    """
    Flags potentially inaccurate AWS service descriptions.

    Args:
        text: blog draft text

    Returns:
        List of flagged phrases with suggested corrections
    """
    # Simple rule-based checks — in prod use a RAG knowledge base
    known_corrections = {
        "bedrock nova": "Correct: Amazon Nova Pro / Lite / Micro are Bedrock-hosted models.",
        "agentcore is free": "Verify: AgentCore Runtime has usage-based pricing. Check AWS pricing page.",
        "mem0 is open source": "Correct: Mem0 has both OSS and cloud-hosted tiers.",
    }
    flags = []
    text_lower = text.lower()
    for phrase, note in known_corrections.items():
        if phrase in text_lower:
            flags.append(f"⚠️  Found '{phrase}' → {note}")
    return "\n".join(flags) if flags else "✅ No obvious inaccuracies detected."


@tool
def score_readability(text: str) -> dict:
    """
    Computes basic readability metrics for the draft.

    Args:
        text: blog draft text

    Returns:
        Dict with word count, avg sentence length, heading count
    """
    words = text.split()
    sentences = text.split(".")
    headings = [l for l in text.splitlines() if l.startswith("#")]
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "avg_words_per_sentence": round(len(words) / max(len(sentences), 1), 1),
        "heading_count": len(headings),
        "code_block_count": text.count("```"),
    }


def build_reviewer_agent(memory: AgentMemoryLayer) -> Agent:
    model = BedrockModel(
        model_id=os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        temperature=0.1,
        max_tokens=2048,
    )
    memory_ctx = memory.format_for_prompt(query="blog review technical accuracy", limit=3)
    system_prompt = REVIEWER_SYSTEM_PROMPT + f"\n\n## Review History\n{memory_ctx}"

    agent = Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[check_aws_accuracy, score_readability],
    )
    return agent


def run_reviewer(draft: str, memory: AgentMemoryLayer) -> str:
    """Run ReviewerAgent and persist the review verdict to Mem0."""
    agent = build_reviewer_agent(memory)
    result = agent(f"Please review this blog draft:\n\n{draft}")
    response = str(result)

    memory.add(
        content=f"Review completed. Verdict: {response[:300]}",
        agent_id="reviewer_agent",
    )
    return response
