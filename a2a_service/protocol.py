"""A2A (Agent2Agent) protocol Pydantic models following JSON-RPC 2.0 binding."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class A2ASkill(BaseModel):
    """Describes a capability advertised in the Agent Card."""

    id: str
    name: str
    description: str
    tags: List[str] = Field(default_factory=list)
    inputModes: List[str] = Field(default_factory=lambda: ["application/json", "text/plain"])
    outputModes: List[str] = Field(default_factory=lambda: ["application/json"])


class A2ACapabilities(BaseModel):
    """Supported protocol features for the A2A agent."""

    streaming: bool = False
    pushNotifications: bool = False
    stateTransitionHistory: bool = True


class A2ASupportedInterface(BaseModel):
    """Protocol binding endpoint declared on the Agent Card."""

    url: str
    protocolBinding: str = "JSONRPC"
    protocolVersion: str = "1.0"


class A2AAgentCard(BaseModel):
    """Discovery metadata served at /.well-known/agent-card.json and /.well-known/agent.json."""

    name: str
    description: str
    version: str = "1.0.0"
    protocolVersion: str = "0.2.5"
    url: str
    supportedInterfaces: List[A2ASupportedInterface] = Field(default_factory=list)
    capabilities: A2ACapabilities = Field(default_factory=A2ACapabilities)
    defaultInputModes: List[str] = Field(default_factory=lambda: ["application/json", "text/plain"])
    defaultOutputModes: List[str] = Field(default_factory=lambda: ["application/json"])
    skills: List[A2ASkill] = Field(default_factory=list)


class A2APart(BaseModel):
    """Typed content part inside an A2A message or artifact."""

    kind: Literal["text", "data"]
    text: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


class A2AMessage(BaseModel):
    """A2A communication turn between client and agent."""

    role: Literal["user", "agent"]
    messageId: str = Field(default_factory=lambda: str(uuid.uuid4()))
    parts: List[A2APart] = Field(default_factory=list)
    timestamp: str = Field(default_factory=_now_iso)


class A2AArtifact(BaseModel):
    """Structured output artifact produced by an A2A task."""

    artifactId: str = Field(default_factory=lambda: f"art-{uuid.uuid4().hex[:10]}")
    name: str = "verification_report"
    description: str = ""
    parts: List[A2APart] = Field(default_factory=list)


class A2ATaskStatus(BaseModel):
    """Lifecycle status of an A2A task."""

    state: Literal["submitted", "working", "input-required", "completed", "failed", "canceled"]
    timestamp: str = Field(default_factory=_now_iso)
    message: Optional[A2AMessage] = None


class A2ATask(BaseModel):
    """Stateful unit of work returned by message/send and tasks/get."""

    id: str = Field(default_factory=lambda: f"task-{uuid.uuid4().hex[:12]}")
    contextId: str = Field(default_factory=lambda: f"ctx-{uuid.uuid4().hex[:10]}")
    status: A2ATaskStatus
    history: List[A2AMessage] = Field(default_factory=list)
    artifacts: List[A2AArtifact] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class JSONRPCError(BaseModel):
    """Standard JSON-RPC 2.0 error object."""

    code: int
    message: str
    data: Optional[Any] = None


class JSONRPCRequest(BaseModel):
    """JSON-RPC 2.0 request envelope for A2A methods."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: Union[str, int]
    method: Literal["message/send", "tasks/get", "tasks/cancel"]
    params: Dict[str, Any] = Field(default_factory=dict)


class JSONRPCResponse(BaseModel):
    """JSON-RPC 2.0 response envelope."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: Union[str, int, None] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[JSONRPCError] = None
