"""Shared LangGraph workflow state definition."""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class WorkflowState(TypedDict, total=False):
    """Shared state passed across every node in the LangGraph workflow."""

    # Request inputs
    generation_id: str
    subject: str
    topics: str
    detail_level: str
    difficulty: str
    num_questions: int
    question_types: List[str]
    selected_doc_ids: List[str]
    recipient_email: str

    # Document & RAG state
    uploaded_documents: List[Dict[str, Any]]
    extracted_text: str
    retrieved_passages: List[Dict[str, Any]]
    evidence_block: str

    # CrewAI Agent outputs
    notes_markdown: str
    quiz: List[Dict[str, Any]]
    citations: List[str]
    agent_outputs: Dict[str, Any]
    reviewer_feedback: Dict[str, Any]

    # A2A Specialist & Conflict state
    a2a_verification: Dict[str, Any]
    conflicts: List[Dict[str, Any]]
    revision_count: int
    max_revisions: int
    revision_feedback: str
    next_action: str

    # Human-in-the-loop Approval state
    approval_status: str
    teacher_comments: str
    approved_by: str

    # Automation & Email Delivery state
    n8n_result: Dict[str, Any]
    email_result: Dict[str, Any]
    final_output: Dict[str, Any]

    # Observability
    workflow_trace: List[Dict[str, Any]]
    status: str
    error: str
