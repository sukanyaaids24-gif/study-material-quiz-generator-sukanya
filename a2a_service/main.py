"""FastAPI standalone A2A Specialist Agent service."""

from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import Depends, FastAPI, Header, HTTPException, status

from a2a_service.protocol import (
    A2AAgentCard,
    A2AArtifact,
    A2ACapabilities,
    A2AMessage,
    A2APart,
    A2ASkill,
    A2ASupportedInterface,
    A2ATask,
    A2ATaskStatus,
    JSONRPCError,
    JSONRPCRequest,
    JSONRPCResponse,
)
from a2a_service.specialist import A2ASpecialistVerifier
from config import get_settings

logger = logging.getLogger("a2a_service")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Study Material A2A Specialist Service",
    description="Independent A2A-compliant technical verification & evidence-grounding agent.",
    version="1.0.0",
)

_TASKS: Dict[str, A2ATask] = {}
_VERIFIER = A2ASpecialistVerifier()


def _verify_auth(x_a2a_token: str | None = Header(default=None)) -> None:
    settings = get_settings()
    expected = settings.a2a_auth_token
    if expected and x_a2a_token != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-A2A-Token header.",
        )


def build_agent_card() -> A2AAgentCard:
    settings = get_settings()
    base_url = settings.a2a_service_url
    return A2AAgentCard(
        name="Evidence & Technical Verification Specialist",
        description=(
            "Independent specialist agent that verifies study notes, quiz questions, "
            "answers, and citations strictly against retrieved RAG passages."
        ),
        version="1.0.0",
        url=f"{base_url}/a2a/v1",
        supportedInterfaces=[
            A2ASupportedInterface(
                url=f"{base_url}/a2a/v1",
                protocolBinding="JSONRPC",
                protocolVersion="1.0",
            )
        ],
        capabilities=A2ACapabilities(
            streaming=False,
            pushNotifications=False,
            stateTransitionHistory=True,
        ),
        skills=[
            A2ASkill(
                id="verify-study-content",
                name="Verify Study Notes and Quiz Evidence",
                description="Audits study notes and quiz items against RAG passages and flags unsupported claims.",
                tags=["verification", "rag", "fact-checking", "education"],
            )
        ],
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "a2a-specialist", "tasks_stored": len(_TASKS)}


@app.get("/.well-known/agent-card.json")
@app.get("/.well-known/agent.json")
def get_agent_card() -> Dict[str, Any]:
    return build_agent_card().model_dump()


@app.post("/a2a/v1", dependencies=[Depends(_verify_auth)])
def handle_jsonrpc(req: JSONRPCRequest) -> Dict[str, Any]:
    if req.method == "message/send":
        return _handle_message_send(req).model_dump()
    if req.method == "tasks/get":
        return _handle_tasks_get(req).model_dump()
    if req.method == "tasks/cancel":
        return _handle_tasks_cancel(req).model_dump()

    return JSONRPCResponse(
        id=req.id,
        error=JSONRPCError(code=-32601, message=f"Method '{req.method}' not found."),
    ).model_dump()


def _extract_payload(params: Dict[str, Any]) -> Dict[str, Any]:
    message_raw = params.get("message") or {}
    parts = message_raw.get("parts") or []
    merged: Dict[str, Any] = {}
    for part in parts:
        if isinstance(part, dict) and part.get("kind") == "data" and isinstance(part.get("data"), dict):
            merged.update(part["data"])
    if not merged and isinstance(params.get("metadata"), dict):
        merged.update(params["metadata"])
    return merged


def _handle_message_send(req: JSONRPCRequest) -> JSONRPCResponse:
    try:
        payload = _extract_payload(req.params)
        if not payload:
            return JSONRPCResponse(
                id=req.id,
                error=JSONRPCError(
                    code=-32602,
                    message="Invalid params: message.parts must include a 'data' part with verification payload.",
                ),
            )

        verification_report = _VERIFIER.verify(payload)
        agent_reply = A2AMessage(
            role="agent",
            parts=[
                A2APart(kind="text", text=verification_report["summary"]),
                A2APart(kind="data", data=verification_report),
            ],
        )
        artifact = A2AArtifact(
            name="evidence_verification_report",
            description="Structured verification report with evidence references and conflict signals.",
            parts=[A2APart(kind="data", data=verification_report)],
        )

        incoming_msg_raw = req.params.get("message") or {}
        incoming_msg = A2AMessage(
            role="user",
            messageId=str(incoming_msg_raw.get("messageId") or "msg-user"),
            parts=[
                A2APart(**p) if isinstance(p, dict) else p
                for p in (incoming_msg_raw.get("parts") or [])
            ],
        )

        task = A2ATask(
            status=A2ATaskStatus(state="completed", message=agent_reply),
            history=[incoming_msg, agent_reply],
            artifacts=[artifact],
            metadata={"subject": payload.get("subject", ""), "topics": payload.get("topics", "")},
        )
        _TASKS[task.id] = task
        logger.info("A2A task %s completed: %s", task.id, verification_report["summary"])
        return JSONRPCResponse(id=req.id, result={"task": task.model_dump()})
    except Exception as exc:
        logger.exception("Error processing A2A message/send")
        return JSONRPCResponse(
            id=req.id,
            error=JSONRPCError(code=-32603, message=f"Internal verification error: {exc}"),
        )


def _handle_tasks_get(req: JSONRPCRequest) -> JSONRPCResponse:
    task_id = str(req.params.get("id") or "")
    task = _TASKS.get(task_id)
    if not task:
        return JSONRPCResponse(
            id=req.id,
            error=JSONRPCError(code=-32001, message=f"Task '{task_id}' not found."),
        )
    return JSONRPCResponse(id=req.id, result={"task": task.model_dump()})


def _handle_tasks_cancel(req: JSONRPCRequest) -> JSONRPCResponse:
    task_id = str(req.params.get("id") or "")
    task = _TASKS.get(task_id)
    if not task:
        return JSONRPCResponse(
            id=req.id,
            error=JSONRPCError(code=-32001, message=f"Task '{task_id}' not found."),
        )
    task.status = A2ATaskStatus(state="canceled")
    return JSONRPCResponse(id=req.id, result={"task": task.model_dump()})


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "a2a_service.main:app",
        host=settings.a2a_host,
        port=settings.a2a_port,
        reload=False,
    )
