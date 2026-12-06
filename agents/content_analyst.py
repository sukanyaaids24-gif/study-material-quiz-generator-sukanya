"""Agent 1: Content Analyst - extracts concepts and builds cited study notes."""

from __future__ import annotations

from crewai import Agent, LLM, Task


def create_content_analyst_agent(llm: LLM) -> Agent:
    """Create the CrewAI Content Analyst agent."""
    return Agent(
        role="Senior Academic Content Analyst",
        goal=(
            "Analyze retrieved course material passages, extract core concepts, definitions, "
            "topics, and subtopics, and synthesize structured study notes with exact source citations."
        ),
        backstory=(
            "You are a meticulous curriculum analyst who never invents facts or citations. "
            "Every definition and explanation you write is strictly grounded in the retrieved "
            "passages provided to you, cited verbatim as [Source: filename, Page: N]."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )


def create_content_analysis_task(
    *,
    agent: Agent,
    subject: str,
    topics: str,
    detail_level: str,
    evidence_block: str,
    revision_feedback: str = "",
) -> Task:
    """Build the CrewAI Task for generating structured study notes."""
    revision_section = ""
    if revision_feedback.strip():
        revision_section = (
            "\n\nREVISION FEEDBACK FROM REVIEWERS (YOU MUST FIX ALL LISTED ISSUES):\n"
            f"{revision_feedback}\n"
        )

    description = (
        f"Subject: {subject}\n"
        f"Requested Topics: {topics}\n"
        f"Detail Level: {detail_level}\n\n"
        "Using ONLY the retrieved evidence passages below, create comprehensive, well-structured "
        "study notes in Markdown.\n"
        "Strict rules:\n"
        "1. Include sections: '## Overview', '## Key Concepts & Definitions', "
        "'## Detailed Topics & Subtopics', and '## Key Takeaways'.\n"
        "2. Attach an exact citation in the format [Source: filename, Page: N] to every concept, "
        "definition, and factual bullet point, matching ONLY the filenames and page numbers in the evidence.\n"
        "3. Never invent page numbers, filenames, or outside facts.\n"
        "4. If the retrieved evidence does not cover a requested topic or concept, explicitly write: "
        "'Sufficient evidence was not found in the uploaded materials for <topic>.'\n"
        f"{revision_section}\n"
        "RETRIEVED EVIDENCE PASSAGES:\n"
        f"{evidence_block}"
    )

    return Task(
        description=description,
        expected_output=(
            "Well-structured Markdown study notes strictly grounded in the provided passages, "
            "with [Source: filename, Page: N] citations on every factual claim."
        ),
        agent=agent,
    )
