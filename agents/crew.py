"""CrewAI multi-agent coordinator and structured output parsers."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from crewai import Crew, Process

from agents.accuracy_reviewer import create_accuracy_review_task, create_accuracy_reviewer_agent
from agents.content_analyst import create_content_analysis_task, create_content_analyst_agent
from agents.llm_factory import build_crewai_llm
from agents.quiz_creator import create_quiz_creation_task, create_quiz_creator_agent
from config import Settings, get_settings


def _loads_json_relaxed(raw_json: str) -> Any:
    try:
        return json.loads(raw_json)
    except json.JSONDecodeError:
        # Sanitize stray backslashes (e.g. LaTeX formulas like \|w\| or \theta)
        sanitized = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw_json)
        return json.loads(sanitized)


def extract_json_block(raw_text: str, expect_list: bool = False) -> Any:
    """Extract and parse a JSON object or array from potentially fenced LLM output."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response when JSON was expected.")

    # Strip ```json ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = _loads_json_relaxed(text)
        if expect_list and isinstance(parsed, dict) and "questions" in parsed:
            return parsed["questions"]
        return parsed
    except json.JSONDecodeError:
        pass

    pattern = r"\[[\s\S]*\]" if expect_list else r"\{[\s\S]*\}"
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"Could not find valid JSON in LLM output: {text[:300]}")
    return _loads_json_relaxed(match.group(0))


def _normalize_quiz_items(raw_items: Any, default_difficulty: str) -> List[Dict[str, Any]]:
    if not isinstance(raw_items, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            continue
        q_type = str(item.get("type", "mcq")).strip().lower()
        if q_type not in {"mcq", "true_false", "short_answer"}:
            q_type = "mcq"
        options = item.get("options") or []
        if not isinstance(options, list):
            options = []
        if q_type == "true_false" and not options:
            options = ["True", "False"]
        normalized.append(
            {
                "id": str(item.get("id") or f"Q{idx}"),
                "type": q_type,
                "difficulty": str(item.get("difficulty") or default_difficulty),
                "question": str(item.get("question") or "").strip(),
                "options": [str(o) for o in options],
                "correct_answer": str(item.get("correct_answer") or "").strip(),
                "explanation": str(item.get("explanation") or "").strip(),
                "citation": str(item.get("citation") or "").strip(),
            }
        )
    return normalized


class StudyMaterialCrew:
    """Encapsulates the three CrewAI agents (Content Analyst, Quiz Creator, Accuracy Reviewer)."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            self._llm = build_crewai_llm(self.settings)
        return self._llm

    def run_content_analyst(
        self,
        *,
        subject: str,
        topics: str,
        detail_level: str,
        evidence_block: str,
        revision_feedback: str = "",
    ) -> Dict[str, Any]:
        llm = self._get_llm()
        agent = create_content_analyst_agent(llm)
        task = create_content_analysis_task(
            agent=agent,
            subject=subject,
            topics=topics,
            detail_level=detail_level,
            evidence_block=evidence_block,
            revision_feedback=revision_feedback,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        result = crew.kickoff()
        notes_md = str(result.raw if hasattr(result, "raw") else result).strip()
        return {
            "agent": "Content Analyst",
            "role": agent.role,
            "notes_markdown": notes_md,
        }

    def run_quiz_creator(
        self,
        *,
        subject: str,
        topics: str,
        difficulty: str,
        num_questions: int,
        question_types: List[str],
        evidence_block: str,
        notes_markdown: str,
        revision_feedback: str = "",
    ) -> Dict[str, Any]:
        llm = self._get_llm()
        agent = create_quiz_creator_agent(llm)
        task = create_quiz_creation_task(
            agent=agent,
            subject=subject,
            topics=topics,
            difficulty=difficulty,
            num_questions=num_questions,
            question_types=question_types,
            evidence_block=evidence_block,
            notes_markdown=notes_markdown,
            revision_feedback=revision_feedback,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        result = crew.kickoff()
        raw_output = str(result.raw if hasattr(result, "raw") else result).strip()
        parsed = extract_json_block(raw_output, expect_list=True)
        quiz = _normalize_quiz_items(parsed, default_difficulty=difficulty)
        return {
            "agent": "Quiz Creator",
            "role": agent.role,
            "quiz": quiz,
            "raw_output": raw_output,
        }

    def run_accuracy_reviewer(
        self,
        *,
        subject: str,
        topics: str,
        notes_markdown: str,
        quiz: List[Dict[str, Any]],
        evidence_block: str,
    ) -> Dict[str, Any]:
        llm = self._get_llm()
        agent = create_accuracy_reviewer_agent(llm)
        task = create_accuracy_review_task(
            agent=agent,
            subject=subject,
            topics=topics,
            notes_markdown=notes_markdown,
            quiz=quiz,
            evidence_block=evidence_block,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        result = crew.kickoff()
        raw_output = str(result.raw if hasattr(result, "raw") else result).strip()
        parsed = extract_json_block(raw_output, expect_list=False)
        if not isinstance(parsed, dict):
            parsed = {"approved": False, "summary": raw_output, "revision_instructions": raw_output}

        feedback = {
            "agent": "Accuracy Reviewer",
            "role": agent.role,
            "approved": bool(parsed.get("approved", False)),
            "overall_accuracy_score": float(parsed.get("overall_accuracy_score", 0.0)),
            "notes_issues": list(parsed.get("notes_issues") or []),
            "rejected_questions": list(parsed.get("rejected_questions") or []),
            "unsupported_claims": list(parsed.get("unsupported_claims") or []),
            "incorrect_answers": list(parsed.get("incorrect_answers") or []),
            "revision_instructions": str(parsed.get("revision_instructions") or ""),
            "summary": str(parsed.get("summary") or ""),
            "raw_output": raw_output,
        }
        return feedback
