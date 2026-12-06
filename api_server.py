"""FastAPI backend bridge for n8n workflow webhooks and external automation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import get_settings
from database.db import get_db
from workflow.graph import WorkflowRunner

app = FastAPI(
    title="Study Material & Quiz Generator API Bridge",
    description="REST API consumed by n8n workflows to trigger generations, record results, and log email deliveries.",
    version="1.0.0",
)


class RunGenerationRequest(BaseModel):
    subject: str
    topics: str
    detail_level: str = "standard"
    difficulty: str = "medium"
    num_questions: int = 5
    question_types: List[str] = Field(default_factory=lambda: ["mcq", "true_false", "short_answer"])
    selected_doc_ids: List[str] = Field(default_factory=list)


class N8NRecordRequest(BaseModel):
    n8n_execution_id: str = ""
    resume_url: str = ""
    status: str = ""
    approval_status: str = ""


class EmailLogRequest(BaseModel):
    generation_id: str
    recipient: str
    subject: str
    status: str = "delivered"
    message_id: str = ""
    provider: str = "n8n_smtp"
    n8n_execution_id: str = ""
    error_message: str = ""


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "study-material-api"}


@app.post("/api/generations/run")
def trigger_generation(req: RunGenerationRequest) -> Dict[str, Any]:
    runner = WorkflowRunner()
    try:
        result = runner.run_generation(
            subject=req.subject,
            topics=req.topics,
            detail_level=req.detail_level,
            difficulty=req.difficulty,
            num_questions=req.num_questions,
            question_types=req.question_types,
            selected_doc_ids=req.selected_doc_ids,
        )
        return {
            "generation_id": result["id"],
            "status": result["status"],
            "approval_status": result["approval_status"],
            "conflicts_count": len(result.get("conflicts") or []),
            "citations": result.get("citations") or [],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/generations/{generation_id}")
def get_generation(generation_id: str) -> Dict[str, Any]:
    db = get_db()
    gen = db.get_generation(generation_id)
    if not gen:
        raise HTTPException(status_code=404, detail="Generation not found.")
    return gen


@app.post("/api/generations/{generation_id}/n8n-record")
def record_n8n_metadata(generation_id: str, req: N8NRecordRequest) -> Dict[str, Any]:
    db = get_db()
    gen = db.get_generation(generation_id)
    if not gen:
        raise HTTPException(status_code=404, detail="Generation not found.")
    merged_n8n = {**(gen.get("n8n_result") or {}), **req.model_dump()}
    updated = db.update_generation(generation_id, n8n_result=merged_n8n)
    return {"generation_id": updated["id"], "n8n_result": updated["n8n_result"]}


@app.post("/api/email/log")
def record_email_log(req: EmailLogRequest) -> Dict[str, Any]:
    db = get_db()
    gen = db.get_generation(req.generation_id)
    if not gen:
        raise HTTPException(status_code=404, detail="Generation not found.")
    if gen.get("approval_status") != "approved":
        raise HTTPException(
            status_code=403,
            detail="Cannot record external email delivery for unapproved generation.",
        )
    log = db.add_email_log(
        generation_id=req.generation_id,
        recipient=req.recipient,
        subject=req.subject,
        status=req.status,
        message_id=req.message_id,
        provider=req.provider,
        n8n_execution_id=req.n8n_execution_id,
        error_message=req.error_message,
    )
    return log


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run("api_server:app", host="127.0.0.1", port=8000, reload=False)
