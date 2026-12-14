"""
Vera — magicpin AI Challenge Candidate Bot
=========================================
Implements both:
1. FastAPI HTTP server exposing the 5 required endpoints (+ /v1/teardown)
2. Top-level `compose(category, merchant, trigger, customer=None)` function
   for offline submission generation & direct evaluation.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from vera import __version__
from vera.composer import HybridComposer
from vera.grounding import is_customer_contactable
from vera.llm_client import LLMClient
from vera.models import (
    VALID_SCOPES,
    ContextPushRequest,
    ReplyRequest,
    TickAction,
    TickRequest,
    TickResponse,
    utc_now_iso,
)
from vera.reply_handler import ReplyHandler
from vera.store import StateStore

MAX_ACTIONS_PER_TICK = 20

app = FastAPI(
    title="Vera Merchant AI Assistant",
    version=__version__,
    description="4-context grounded merchant & customer WhatsApp engagement engine",
)

store = StateStore()
llm_client = LLMClient()
composer = HybridComposer(llm_client=llm_client)
reply_handler = ReplyHandler(store=store, llm_client=llm_client)


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Standalone composition contract (challenge-brief.md §7.1).
    Returns dict with keys: body, cta, send_as, suppression_key, rationale (+ template metadata).
    """
    return composer.compose(category=category, merchant=merchant, trigger=trigger, customer=customer)


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - store.started_at),
        "contexts_loaded": store.counts(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    return {
        "team_name": os.getenv("TEAM_NAME", "Vera Grounded AI"),
        "team_members": [m.strip() for m in os.getenv("TEAM_MEMBERS", "Amit").split(",") if m.strip()],
        "model": llm_client.model if llm_client.is_available else "deterministic-grounded-v1",
        "approach": (
            "4-context deterministic fact-grounding + trigger-kind prompt router + "
            "compliance/anti-taboo validator + stateful multi-turn intent/auto-reply machine"
        ),
        "contact_email": os.getenv("CONTACT_EMAIL", "team@example.com"),
        "version": __version__,
        "submitted_at": "2026-04-26T08:00:00Z",
    }


@app.post("/v1/context")
async def push_context(body: ContextPushRequest) -> JSONResponse:
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"scope must be one of {sorted(VALID_SCOPES)}",
            },
        )

    accepted, info, cur_version = store.upsert_context(
        scope=body.scope,
        context_id=body.context_id,
        version=body.version,
        payload=body.payload,
        delivered_at=body.delivered_at,
    )
    if not accepted:
        return JSONResponse(
            status_code=409,
            content={
                "accepted": False,
                "reason": info,
                "current_version": cur_version,
            },
        )

    return JSONResponse(
        status_code=200,
        content={
            "accepted": True,
            "ack_id": info,
            "stored_at": utc_now_iso(),
        },
    )


@app.post("/v1/tick", response_model=TickResponse)
async def tick(body: TickRequest) -> TickResponse:
    store.last_simulated_now = body.now

    # Gather eligible triggers and prioritize by urgency (descending)
    candidates: list[tuple[int, str, dict[str, Any]]] = []
    for trg_id in body.available_triggers:
        trg = store.get_context("trigger", trg_id)
        if not trg:
            continue
        suppression_key = trg.get("suppression_key") or ""
        if store.is_suppressed(suppression_key, trg_id):
            continue
        merchant_id = trg.get("merchant_id") or (trg.get("payload") or {}).get("merchant_id")
        if not merchant_id:
            continue
        if store.is_merchant_in_cooldown(merchant_id, body.now):
            continue
        urgency = int(trg.get("urgency") or 1)
        candidates.append((urgency, trg_id, trg))

    candidates.sort(key=lambda item: item[0], reverse=True)

    actions: list[TickAction] = []
    seen_conv_pairs: set[tuple[str, str]] = set()

    for _, trg_id, trg in candidates:
        if len(actions) >= MAX_ACTIONS_PER_TICK:
            break

        merchant_id = trg.get("merchant_id") or (trg.get("payload") or {}).get("merchant_id")
        merchant = store.get_context("merchant", merchant_id)
        if not merchant:
            continue

        cat_slug = merchant.get("category_slug") or (trg.get("payload") or {}).get("category")
        category = store.get_context("category", cat_slug) if cat_slug else None
        if not category:
            continue

        customer_id = trg.get("customer_id")
        customer = store.get_context("customer", customer_id) if customer_id else None
        if trg.get("scope") == "customer":
            if not customer:
                continue
            contactable, _ = is_customer_contactable(customer)
            if not contactable:
                continue

        conv_id = f"conv_{merchant_id}_{trg_id}"
        if (merchant_id, conv_id) in seen_conv_pairs or store.get_conversation(conv_id) is not None:
            continue

        composed = composer.compose(
            category=category,
            merchant=merchant,
            trigger=trg,
            customer=customer,
            now_iso=body.now,
        )

        # Register stateful conversation & suppression
        conv = store.get_or_create_conversation(
            conversation_id=conv_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            trigger_id=trg_id,
            trigger_kind=trg.get("kind"),
            send_as=composed["send_as"],
        )
        store.append_turn(
            conversation_id=conv_id,
            from_role=conv.send_as,
            body=composed["body"],
            ts=body.now,
            action="send",
            cta=composed["cta"],
        )
        store.mark_sent(trg_id, composed.get("suppression_key"), body.now)
        seen_conv_pairs.add((merchant_id, conv_id))

        actions.append(
            TickAction(
                conversation_id=conv_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as=composed["send_as"],
                trigger_id=trg_id,
                template_name=composed["template_name"],
                template_params=composed["template_params"],
                body=composed["body"],
                cta=composed["cta"],
                suppression_key=composed["suppression_key"],
                rationale=composed["rationale"],
            )
        )

    return TickResponse(actions=actions)


@app.post("/v1/reply")
async def reply(body: ReplyRequest) -> dict[str, Any]:
    return reply_handler.handle_reply(
        conversation_id=body.conversation_id,
        merchant_id=body.merchant_id,
        customer_id=body.customer_id,
        from_role=body.from_role,
        message=body.message,
        received_at=body.received_at,
        turn_number=body.turn_number,
    )


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    """Wipe all stored contexts and conversation state at end of test."""
    store.reset()
    return {"status": "wiped", "contexts_loaded": store.counts()}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("bot:app", host="0.0.0.0", port=port, reload=False)
