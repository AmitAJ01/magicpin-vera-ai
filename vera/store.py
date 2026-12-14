"""Thread-safe stateful store for contexts, conversations, and suppression."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from vera.models import (
    VALID_SCOPES,
    ConversationState,
    ConversationTurn,
    parse_iso_dt,
    utc_now_iso,
)


class StateStore:
    """In-memory stateful store for Vera's 4 contexts and active conversations."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.started_at: float = datetime.now(timezone.utc).timestamp()
        # (scope, context_id) -> {"version": int, "payload": dict, "delivered_at": str}
        self._contexts: dict[tuple[str, str], dict[str, Any]] = {}
        # conversation_id -> ConversationState
        self._conversations: dict[str, ConversationState] = {}
        # suppression_key -> timestamp ISO when triggered
        self._suppressed_keys: dict[str, str] = {}
        # trigger_id -> conversation_id already initiated
        self._sent_triggers: dict[str, str] = {}
        # merchant_id -> ISO timestamp until which outreach is suppressed (e.g. opt-out or wait)
        self._merchant_cooldown_until: dict[str, str] = {}
        # merchant_id -> list of recent incoming messages for cross-conversation auto-reply detection
        self._merchant_recent_auto_replies: dict[str, list[str]] = {}
        # current simulated clock (updated by /v1/tick and /v1/reply)
        self.last_simulated_now: Optional[str] = None

    def reset(self) -> None:
        """Wipe all stored contexts and conversation state (for /v1/teardown)."""
        with self._lock:
            self._contexts.clear()
            self._conversations.clear()
            self._suppressed_keys.clear()
            self._sent_triggers.clear()
            self._merchant_cooldown_until.clear()
            self._merchant_recent_auto_replies.clear()
            self.last_simulated_now = None

    # ------------------------------------------------------------------
    # Context management
    # ------------------------------------------------------------------

    def upsert_context(
        self, scope: str, context_id: str, version: int, payload: dict[str, Any], delivered_at: Optional[str] = None
    ) -> tuple[bool, str, int]:
        """
        Store or update a context atomically.
        Returns (accepted, reason_or_ack, current_version).
        """
        if scope not in VALID_SCOPES:
            return False, "invalid_scope", 0

        with self._lock:
            key = (scope, context_id)
            cur = self._contexts.get(key)
            if cur is not None and cur["version"] >= version:
                return False, "stale_version", cur["version"]

            self._contexts[key] = {
                "version": version,
                "payload": payload,
                "delivered_at": delivered_at or utc_now_iso(),
            }
            return True, f"ack_{context_id}_v{version}", version

    def get_context(self, scope: str, context_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._contexts.get((scope, context_id))
            return entry["payload"] if entry else None

    def get_context_version(self, scope: str, context_id: str) -> int:
        with self._lock:
            entry = self._contexts.get((scope, context_id))
            return entry["version"] if entry else 0

    def counts(self) -> dict[str, int]:
        with self._lock:
            result = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
            for scope, _ in self._contexts:
                result[scope] = result.get(scope, 0) + 1
            return result

    # ------------------------------------------------------------------
    # Suppression & cooldowns
    # ------------------------------------------------------------------

    def is_suppressed(self, suppression_key: Optional[str], trigger_id: str) -> bool:
        with self._lock:
            if trigger_id in self._sent_triggers:
                return True
            if suppression_key and suppression_key in self._suppressed_keys:
                return True
            return False

    def mark_sent(self, trigger_id: str, suppression_key: Optional[str], now_iso: str) -> None:
        with self._lock:
            self._sent_triggers[trigger_id] = now_iso
            if suppression_key:
                self._suppressed_keys[suppression_key] = now_iso

    def is_merchant_in_cooldown(self, merchant_id: str, now_iso: Optional[str]) -> bool:
        with self._lock:
            until_iso = self._merchant_cooldown_until.get(merchant_id)
            if not until_iso:
                return False
            now_dt = parse_iso_dt(now_iso) or datetime.now(timezone.utc)
            until_dt = parse_iso_dt(until_iso)
            if until_dt and now_dt < until_dt:
                return True
            return False

    def set_merchant_cooldown(self, merchant_id: str, base_iso: Optional[str], seconds: int) -> None:
        with self._lock:
            base_dt = parse_iso_dt(base_iso) or datetime.now(timezone.utc)
            until_dt = base_dt + timedelta(seconds=seconds)
            self._merchant_cooldown_until[merchant_id] = until_dt.isoformat()

    def record_merchant_auto_reply(self, merchant_id: str, normalized_msg: str) -> int:
        """Track consecutive/repeated auto-replies per merchant across conversations too."""
        with self._lock:
            hist = self._merchant_recent_auto_replies.setdefault(merchant_id, [])
            hist.append(normalized_msg)
            # Keep last 10
            if len(hist) > 10:
                del hist[:-10]
            return hist.count(normalized_msg)

    def clear_merchant_auto_reply(self, merchant_id: str) -> None:
        with self._lock:
            self._merchant_recent_auto_replies.pop(merchant_id, None)

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    def get_conversation(self, conversation_id: str) -> Optional[ConversationState]:
        with self._lock:
            return self._conversations.get(conversation_id)

    def get_or_create_conversation(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: Optional[str] = None,
        trigger_id: Optional[str] = None,
        trigger_kind: Optional[str] = None,
        send_as: str = "vera",
    ) -> ConversationState:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                conv = ConversationState(
                    conversation_id=conversation_id,
                    merchant_id=merchant_id,
                    customer_id=customer_id,
                    trigger_id=trigger_id,
                    trigger_kind=trigger_kind,
                    send_as="merchant_on_behalf" if send_as == "merchant_on_behalf" else "vera",
                    last_updated=utc_now_iso(),
                )
                self._conversations[conversation_id] = conv
            return conv

    def append_turn(
        self,
        conversation_id: str,
        from_role: str,
        body: str,
        ts: Optional[str] = None,
        action: Optional[str] = None,
        cta: Optional[str] = None,
    ) -> None:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                return
            ts_val = ts or utc_now_iso()
            conv.turns.append(
                ConversationTurn(ts=ts_val, from_role=from_role, body=body, action=action, cta=cta)
            )
            if from_role in ("vera", "merchant_on_behalf", "bot") and body:
                conv.sent_bodies.append(body)
            conv.last_updated = ts_val

    def find_latest_merchant_conversation(self, merchant_id: str) -> Optional[ConversationState]:
        with self._lock:
            candidates = [c for c in self._conversations.values() if c.merchant_id == merchant_id]
            if not candidates:
                return None
            return candidates[-1]

    def has_sent_body(self, conversation_id: str, body: str) -> bool:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if not conv:
                return False
            norm = " ".join(body.lower().split())
            return any(" ".join(prev.lower().split()) == norm for prev in conv.sent_bodies)
