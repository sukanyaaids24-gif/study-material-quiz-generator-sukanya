"""Agent 3: Accuracy Reviewer - audits notes and quizzes against retrieved evidence."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from crewai import Agent, LLM, Task


def create_accuracy_reviewer_agent(llm: LLM) -> Agent:
    """Create the CrewAI Accuracy Reviewer agent."""
    return Agent(
        role="Academic Fact-Checker & Quality Reviewer",
        goal=(
            "Verify every claim in the study notes and every question, answer, and explanation "
            "in the quiz strictly against the retrieved evidence passages. Reject unsupported or "
            "inaccurate content with actionable revision instructions."
        ),
        backstory=(
            "You are an uncompromising academic auditor. You cross-check every sentence and "
            "every quiz answer against the source text and page citations, rejecting anything "
            "unsupported, misleading, or factually wrong."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )


def create_accuracy_review_task(
    *,
    agent: Agent,
    subject: str,
    topics: str,
    notes_markdown: str,
    quiz: List[Dict[str, Any]],
    evidence_block: str,
) -> Task:
    """Build the CrewAI Task for reviewing accuracy and citation grounding."""
    quiz_json = json.dumps(quiz, indent=2, ensure_ascii=False)
    description = (
        f"Subject: {subject}\n"
        f"Topics: {topics}\n\n"
        "Audit the generated Study Notes and Quiz Questions against the Retrieved Evidence Passages.\n"
        "Check for:\n"
        "1. Factual accuracy against the passages.\n"
        "2. Unsupported claims or questions not backed by the retrieved text.\n"
        "3. Incorrect answers or misleading explanations.\n"
        "4. Invented or mismatched [Source: filename, Page: N] citations.\n\n"
        "Return ONLY a valid JSON object with these exact keys:\n"
        '- "approved": boolean (true ONLY if all notes and quiz items are accurate and supported)\n'
        '- "overall_accuracy_score": number between 0.0 and 1.0\n'
        '- "notes_issues": list of strings describing any unsupported/inaccurate statements in notes\n'
        '- "rejected_questions": list of objects {"id": str, "reason": str, "evidence_citation": str}\n'
        '- "unsupported_claims": list of strings\n'
        '- "incorrect_answers": list of objects {"id": str, "given_answer": str, "expected_from_evidence": str}\n'
        '- "revision_instructions": string summarizing concrete fixes if approved is false\n'
        '- "summary": string summarizing the review decision\n\n'
        "STUDY NOTES TO AUDIT:\n"
        f"{notes_markdown[:3500]}\n\n"
        "QUIZ QUESTIONS TO AUDIT:\n"
        f"{quiz_json[:4000]}\n\n"
        "RETRIEVED EVIDENCE PASSAGES:\n"
        f"{evidence_block}"
    )

    return Task(
        description=description,
        expected_output="A valid JSON audit report object with approval boolean and specific issue lists.",
        agent=agent,
    )
