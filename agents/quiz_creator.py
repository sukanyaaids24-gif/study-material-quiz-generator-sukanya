"""Agent 2: Quiz Creator - generates evidence-backed MCQs, True/False, and Short Answer items."""

from __future__ import annotations

from typing import List

from crewai import Agent, LLM, Task


def create_quiz_creator_agent(llm: LLM) -> Agent:
    """Create the CrewAI Quiz Creator agent."""
    return Agent(
        role="Assessment & Quiz Design Specialist",
        goal=(
            "Create accurate, pedagogical quiz questions (MCQs, True/False, and Short Answer) "
            "with verified answers, explanations, and exact citations strictly from retrieved passages."
        ),
        backstory=(
            "You are an experienced university examiner who writes fair, unambiguous questions. "
            "You never include trivia or claims absent from the course passages, and you always "
            "cite the exact source document and page supporting the correct answer."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )


def create_quiz_creation_task(
    *,
    agent: Agent,
    subject: str,
    topics: str,
    difficulty: str,
    num_questions: int,
    question_types: List[str],
    evidence_block: str,
    notes_markdown: str,
    revision_feedback: str = "",
) -> Task:
    """Build the CrewAI Task for generating structured JSON quiz items."""
    types_str = ", ".join(question_types) if question_types else "mcq, true_false, short_answer"
    revision_section = ""
    if revision_feedback.strip():
        revision_section = (
            "\n\nREVISION FEEDBACK FROM REVIEWERS (FIX OR REPLACE FLAGGED QUESTIONS):\n"
            f"{revision_feedback}\n"
        )

    description = (
        f"Subject: {subject}\n"
        f"Topics: {topics}\n"
        f"Difficulty: {difficulty}\n"
        f"Number of Questions: {num_questions}\n"
        f"Allowed Question Types: {types_str}\n\n"
        "Generate a JSON array of quiz questions strictly supported by the retrieved evidence passages "
        "and verified study notes below.\n"
        "Return ONLY valid JSON (a JSON array of objects, no extra commentary).\n"
        "Each object MUST have these exact keys:\n"
        '- "id": string (e.g. "Q1", "Q2", ...)\n'
        '- "type": one of "mcq", "true_false", "short_answer"\n'
        '- "difficulty": string\n'
        '- "question": string\n'
        '- "options": array of 4 strings for "mcq", ["True", "False"] for "true_false", or [] for "short_answer"\n'
        '- "correct_answer": string (must match one of the options exactly for mcq/true_false)\n'
        '- "explanation": string explaining why the answer is correct based on the evidence\n'
        '- "citation": string formatted strictly as "[Source: filename, Page: N]" from the evidence\n\n'
        "Strict rules:\n"
        "1. Do NOT generate unsupported facts or outside knowledge.\n"
        "2. If there is insufficient evidence for the requested number of questions, generate fewer "
        "grounded questions rather than fabricating unsupported ones.\n"
        f"{revision_section}\n"
        "STUDY NOTES CONTEXT:\n"
        f"{notes_markdown[:3000]}\n\n"
        "RETRIEVED EVIDENCE PASSAGES:\n"
        f"{evidence_block}"
    )

    return Task(
        description=description,
        expected_output="A valid JSON array of grounded quiz question objects with citations.",
        agent=agent,
    )
