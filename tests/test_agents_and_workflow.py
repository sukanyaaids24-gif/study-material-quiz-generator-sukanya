"""Tests for CrewAI agent collaboration, LangGraph orchestration, conflict detection, and revision loops."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from a2a_service.client import A2AClientError
from agents.accuracy_reviewer import create_accuracy_review_task, create_accuracy_reviewer_agent
from agents.content_analyst import create_content_analysis_task, create_content_analyst_agent
from agents.crew import extract_json_block
from agents.quiz_creator import create_quiz_creation_task, create_quiz_creator_agent
from crewai import LLM
from database.db import DatabaseManager
from workflow.graph import WorkflowRunner


class _StubRetriever:
    def __init__(self, passages: List[Dict[str, Any]]) -> None:
        self._passages = passages

    def retrieve(self, query: str, top_k: int = 8, doc_ids=None):
        class _P:
            def __init__(self, d: Dict[str, Any]) -> None:
                self._d = d

            def to_dict(self) -> Dict[str, Any]:
                return self._d

        return [_P(p) for p in self._passages]

    @staticmethod
    def format_evidence_block(passages) -> str:
        if not passages:
            return "NO RETRIEVED PASSAGES FOUND."
        return "\n".join(f"{p.to_dict()['citation']}: {p.to_dict()['text']}" for p in passages)


class _StubCrew:
    """Simulates multi-agent output including initial failure followed by successful revision."""

    def __init__(self, approve_on_iteration: int = 2) -> None:
        self.approve_on_iteration = approve_on_iteration
        self.analyst_calls = 0
        self.quiz_calls = 0
        self.reviewer_calls = 0

    def run_content_analyst(self, **kwargs) -> Dict[str, Any]:
        self.analyst_calls += 1
        return {
            "agent": "Content Analyst",
            "role": "Senior Academic Content Analyst",
            "notes_markdown": (
                "## Overview\nGradient descent updates weights iteratively [Source: ml.pdf, Page: 2]."
            ),
        }

    def run_quiz_creator(self, **kwargs) -> Dict[str, Any]:
        self.quiz_calls += 1
        return {
            "agent": "Quiz Creator",
            "role": "Assessment & Quiz Design Specialist",
            "quiz": [
                {
                    "id": "Q1",
                    "type": "mcq",
                    "difficulty": "medium",
                    "question": "How does gradient descent update parameters?",
                    "options": ["Randomly", "Opposite the gradient", "Along the gradient", "Without a learning rate"],
                    "correct_answer": "Opposite the gradient",
                    "explanation": "Updates move opposite the loss gradient.",
                    "citation": "[Source: ml.pdf, Page: 2]",
                }
            ],
        }

    def run_accuracy_reviewer(self, **kwargs) -> Dict[str, Any]:
        self.reviewer_calls += 1
        if self.reviewer_calls < self.approve_on_iteration:
            return {
                "agent": "Accuracy Reviewer",
                "role": "Academic Fact-Checker & Quality Reviewer",
                "approved": False,
                "overall_accuracy_score": 0.4,
                "notes_issues": [],
                "rejected_questions": [
                    {
                        "id": "Q1",
                        "reason": "Clarify learning rate step size in explanation.",
                        "evidence_citation": "[Source: ml.pdf, Page: 2]",
                    }
                ],
                "unsupported_claims": [],
                "incorrect_answers": [],
                "revision_instructions": "Include learning rate alpha in the explanation.",
                "summary": "Revision required on Q1.",
            }
        return {
            "agent": "Accuracy Reviewer",
            "role": "Academic Fact-Checker & Quality Reviewer",
            "approved": True,
            "overall_accuracy_score": 0.96,
            "notes_issues": [],
            "rejected_questions": [],
            "unsupported_claims": [],
            "incorrect_answers": [],
            "revision_instructions": "",
            "summary": "All notes and quiz items verified against evidence.",
        }


class _StubA2AClient:
    def __init__(self, status: str = "approved", agrees: bool = True) -> None:
        self.status = status
        self.agrees = agrees

    def verify_content(self, **kwargs) -> Dict[str, Any]:
        flagged = []
        if self.status != "approved":
            flagged.append(
                {
                    "item_id": "Q1",
                    "severity": "high",
                    "issue_type": "unsupported_question",
                    "reason": "A2A specialist found insufficient evidence for Q1.",
                    "evidence_references": ["[Source: ml.pdf, Page: 2]"],
                }
            )
        return {
            "task_id": "task-stub-1",
            "task_state": "completed",
            "agent_card": {"name": "Specialist", "version": "1.0.0", "endpoint": "http://127.0.0.1:8001/a2a/v1"},
            "rpc_request_id": "rpc-1",
            "report": {
                "verification_status": self.status,
                "overall_confidence": 0.95 if self.status == "approved" else 0.4,
                "flagged_issues": flagged,
                "passage_contradictions": [],
                "agrees_with_reviewer": self.agrees,
                "disagreement_reason": "" if self.agrees else "A2A disagreed with Accuracy Reviewer.",
                "evidence_references": ["[Source: ml.pdf, Page: 2]"],
            },
        }


def test_crewai_agents_and_tasks_instantiate_cleanly() -> None:
    llm = LLM(model="gemini/gemini-2.5-flash", api_key="test-dummy-key")
    analyst = create_content_analyst_agent(llm)
    quiz_maker = create_quiz_creator_agent(llm)
    reviewer = create_accuracy_reviewer_agent(llm)

    t1 = create_content_analysis_task(
        agent=analyst,
        subject="ML",
        topics="Gradient Descent",
        detail_level="standard",
        evidence_block="[Source: ml.pdf, Page: 2] Gradient descent updates parameters.",
    )
    t2 = create_quiz_creation_task(
        agent=quiz_maker,
        subject="ML",
        topics="Gradient Descent",
        difficulty="medium",
        num_questions=3,
        question_types=["mcq", "true_false", "short_answer"],
        evidence_block="[Source: ml.pdf, Page: 2] Gradient descent updates parameters.",
        notes_markdown="## Overview\nGradient descent [Source: ml.pdf, Page: 2].",
    )
    t3 = create_accuracy_review_task(
        agent=reviewer,
        subject="ML",
        topics="Gradient Descent",
        notes_markdown="## Overview\nGradient descent [Source: ml.pdf, Page: 2].",
        quiz=[],
        evidence_block="[Source: ml.pdf, Page: 2] Gradient descent updates parameters.",
    )

    assert analyst.role == "Senior Academic Content Analyst"
    assert quiz_maker.role == "Assessment & Quiz Design Specialist"
    assert reviewer.role == "Academic Fact-Checker & Quality Reviewer"
    assert "[Source: ml.pdf, Page: 2]" in t1.description
    assert "mcq, true_false, short_answer" in t2.description
    assert "Audit the generated Study Notes" in t3.description


def test_extract_json_block_handles_markdown_fences() -> None:
    raw = 'Here is the JSON:\n```json\n[{"id": "Q1", "type": "mcq"}]\n```'
    parsed = extract_json_block(raw, expect_list=True)
    assert isinstance(parsed, list)
    assert parsed[0]["id"] == "Q1"

    latex_raw = '{"explanation": "L2 adds lambda * \\|w\\|_2^2 and \\theta."}'
    parsed_latex = extract_json_block(latex_raw, expect_list=False)
    assert "w" in parsed_latex["explanation"]


def test_workflow_triggers_revision_and_converges_to_pending_approval(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "wf.db")
    doc = db.add_document(
        filename="ml.pdf",
        file_type="pdf",
        file_size_bytes=2048,
        page_count=3,
        chunk_count=4,
        file_path="ml.pdf",
    )
    passages = [
        {
            "chunk_id": "c1",
            "doc_id": doc["id"],
            "filename": "ml.pdf",
            "page_number": 2,
            "citation": "[Source: ml.pdf, Page: 2]",
            "text": "Gradient descent updates parameters opposite the gradient using learning rate alpha.",
            "similarity": 0.91,
        }
    ]

    crew = _StubCrew(approve_on_iteration=2)
    runner = WorkflowRunner(
        db=db,
        retriever=_StubRetriever(passages),  # type: ignore[arg-type]
        crew=crew,  # type: ignore[arg-type]
        a2a_client=_StubA2AClient(status="approved", agrees=True),  # type: ignore[arg-type]
    )

    result = runner.run_generation(
        subject="Machine Learning",
        topics="Gradient Descent",
        selected_doc_ids=[doc["id"]],
    )

    assert crew.reviewer_calls == 2
    assert result["revision_count"] == 1
    assert result["approval_status"] == "pending"
    assert result["status"] == "pending_approval"
    assert result["conflicts"] == []
    assert "[Source: ml.pdf, Page: 2]" in result["citations"]


def test_workflow_escalates_unresolved_conflict_after_max_revisions(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "wf_esc.db")
    doc = db.add_document(
        filename="ml.pdf",
        file_type="pdf",
        file_size_bytes=2048,
        page_count=2,
        chunk_count=2,
        file_path="ml.pdf",
    )
    passages = [
        {
            "chunk_id": "c1",
            "doc_id": doc["id"],
            "filename": "ml.pdf",
            "page_number": 2,
            "citation": "[Source: ml.pdf, Page: 2]",
            "text": "Gradient descent updates parameters iteratively.",
            "similarity": 0.85,
        }
    ]

    crew = _StubCrew(approve_on_iteration=99)  # Never approves -> hits max revisions
    runner = WorkflowRunner(
        db=db,
        retriever=_StubRetriever(passages),  # type: ignore[arg-type]
        crew=crew,  # type: ignore[arg-type]
        a2a_client=_StubA2AClient(status="needs_revision", agrees=False),  # type: ignore[arg-type]
    )

    result = runner.run_generation(
        subject="ML",
        topics="Gradient Descent",
        selected_doc_ids=[doc["id"]],
    )

    assert result["revision_count"] == runner.settings.max_revision_count
    assert result["approval_status"] == "pending"
    assert len(result["conflicts"]) >= 1
    assert any(c["status"] == "escalated_to_teacher" for c in result["conflicts"])


def test_workflow_handles_missing_evidence_without_hallucinating(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "wf_missing.db")
    db.add_document(
        filename="ml.pdf",
        file_type="pdf",
        file_size_bytes=512,
        page_count=1,
        chunk_count=1,
        file_path="ml.pdf",
    )
    runner = WorkflowRunner(
        db=db,
        retriever=_StubRetriever([]),  # type: ignore[arg-type]
        crew=_StubCrew(),  # type: ignore[arg-type]
        a2a_client=_StubA2AClient(),  # type: ignore[arg-type]
    )

    result = runner.run_generation(subject="Quantum Physics", topics="String Theory")
    assert "Sufficient evidence was not found" in result["notes_markdown"]
    assert result["quiz"] == []
    assert any(c["conflict_type"] == "missing_evidence" for c in result["conflicts"])
