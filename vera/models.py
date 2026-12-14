"""Pydantic schemas and internal state models for Vera."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        cleaned = value.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


# ---------------------------------------------------------------------------
# HTTP Request Models (Testing & Evaluation Brief §2)
# ---------------------------------------------------------------------------

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}


class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: Optional[str] = None


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: Optional[str] = None
    turn_number: int = 2


# ---------------------------------------------------------------------------
# HTTP Response Models
# ---------------------------------------------------------------------------


class TickAction(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    send_as: Literal["vera", "merchant_on_behalf"]
    trigger_id: str
    template_name: str
    template_params: list[str]
    body: str
    cta: str
    suppression_key: str
    rationale: str


class TickResponse(BaseModel):
    actions: list[TickAction] = Field(default_factory=list)


class ReplySendResponse(BaseModel):
    action: Literal["send"] = "send"
    body: str
    cta: str
    rationale: str


class ReplyWaitResponse(BaseModel):
    action: Literal["wait"] = "wait"
    wait_seconds: int
    rationale: str


class ReplyEndResponse(BaseModel):
    action: Literal["end"] = "end"
    rationale: str


# ---------------------------------------------------------------------------
# Internal Conversation State
# ---------------------------------------------------------------------------


class ConversationTurn(BaseModel):
    ts: str
    from_role: str
    body: str
    action: Optional[str] = None
    cta: Optional[str] = None


class ConversationState(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    trigger_id: Optional[str] = None
    trigger_kind: Optional[str] = None
    send_as: Literal["vera", "merchant_on_behalf"] = "vera"
    status: Literal["active", "waiting", "ended"] = "active"
    wait_until: Optional[str] = None
    auto_reply_count: int = 0
    unanswered_count: int = 0
    intent_committed: bool = False
    turns: list[ConversationTurn] = Field(default_factory=list)
    sent_bodies: list[str] = Field(default_factory=list)
    last_updated: Optional[str] = None
