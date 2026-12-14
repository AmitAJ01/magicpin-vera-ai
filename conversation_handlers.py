"""Standalone multi-turn handler matching challenge-brief.md §7.4."""

from __future__ import annotations

from typing import Any

from vera.llm_client import LLMClient
from vera.models import ConversationState, ConversationTurn, utc_now_iso
from vera.reply_handler import ReplyHandler
from vera.store import StateStore


def respond(state: ConversationState | dict[str, Any], merchant_message: str) -> dict[str, Any]:
    """
    Given the conversation state so far + the merchant's latest message,
    produce the next action dict (`send`, `wait`, or `end`).
    """
    store = StateStore()
    if isinstance(state, dict):
        conv = ConversationState(**state)
    else:
        conv = state

    # Hydrate into temporary store
    store._conversations[conv.conversation_id] = conv  # noqa: SLF001
    handler = ReplyHandler(store=store, llm_client=LLMClient())
    turn_num = len([t for t in conv.turns if t.from_role in ("merchant", "customer")]) + 2
    return handler.handle_reply(
        conversation_id=conv.conversation_id,
        merchant_id=conv.merchant_id,
        customer_id=conv.customer_id,
        from_role="customer" if conv.send_as == "merchant_on_behalf" else "merchant",
        message=merchant_message,
        received_at=utc_now_iso(),
        turn_number=turn_num,
    )
