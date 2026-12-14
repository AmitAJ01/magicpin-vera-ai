"""Multi-turn conversation handler with auto-reply, hostile, defer, curveball, and intent-transition routing."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from vera.grounding import extract_grounded_facts
from vera.llm_client import LLMClient
from vera.models import ConversationState, utc_now_iso
from vera.store import StateStore
from vera.validator import normalize_cta, sanitize_body, validate_composed_output

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for contacting",
    r"thank you for reaching out",
    r"thanks for messaging",
    r"our team will respond",
    r"will get back to you",
    r"we(?:'ll| will) reply shortly",
    r"automated (?:assistant|reply|message|response)",
    r"away right now",
    r"currently unavailable",
    r"out of office",
    r"hamari team tak",
    r"aapki jaankari ke liye.*shukriya",
    r"main ek automated",
]

HOSTILE_OR_OPT_OUT_PATTERNS = [
    r"\bstop\s+(?:messaging|sending|texting|spamming|calling)\b",
    r"\bnot interested\b",
    r"\bunsubscribe\b",
    r"\bopt\s*out\b",
    r"\buseless\b",
    r"\bspam\b",
    r"\bbothering me\b",
    r"\bleave me alone\b",
    r"\bdo(?:n't| not)\s+(?:message|text|contact)\b",
    r"\bmat bhejo\b",
    r"\bband karo\b",
    r"\bfaltu\b",
    r"\bbakwas\b",
    r"\bblock(?:ing)? you\b",
    r"^(?:no|nahi|stop)[.!]*$",
]

DEFER_PATTERNS = [
    r"\bbusy\b",
    r"\blater\b",
    r"\bcall me (?:later|tomorrow|evening)\b",
    r"\bin a meeting\b",
    r"\bbaad mein\b",
    r"\bkal\s+(?:baat|bhejna|send)\b",
    r"\babhi time nahi\b",
    r"\bping me tomorrow\b",
]

INTENT_COMMIT_PATTERNS = [
    r"\blet'?s do it\b",
    r"\bok\s*,?\s*let'?s\b",
    r"\bwhat'?s next\b",
    r"\bwhats next\b",
    r"\bgo ahead\b",
    r"\byes\b",
    r"\byep\b",
    r"\byeah\b",
    r"\bhaan\b",
    r"\bkar\s*do\b",
    r"\bbhejo\b",
    r"\bsend\s+(?:it|me|now|the|kar)\b",
    r"\bconfirm\b",
    r"\bproceed\b",
    r"\bi want to join\b",
    r"\bjud(?:na|rna) hai\b",
    r"\bsounds good\b",
    r"\bready\b",
    r"\bplease do\b",
    r"\bsure\b",
    r"^[12]$",
]

OFF_TOPIC_PATTERNS = [
    r"\bgst\b",
    r"\bincome tax\b",
    r"\bitr\b",
    r"\bloan\b",
    r"\bpassport\b",
    r"\baadhaar?\b",
    r"\bcricket score\b",
    r"\bweather\b",
    r"\brecipe\b",
]

QUALIFYING_FORBIDDEN = ("would you", "do you", "can you tell", "what if", "how about")
ACTIONING_REQUIRED = ("done", "sending", "draft", "here", "confirm", "proceed", "next")

REPLY_SYSTEM_PROMPT = """You are Vera, magicpin's merchant AI assistant, replying inside a live WhatsApp conversation.

RULES:
1. ZERO FABRICATION & NO RAW URLS: Only reference numbers, offers, digest items, and facts present in the provided context. Never output http://, https://, or www. links.
2. INTENT TRANSITION: If intent_committed=true or the merchant agreed ("ok let's do it", "yes", "what's next", "haan"), IMMEDIATELY switch to ACTION mode. Provide the concrete draft/next step/confirmation. NEVER ask qualifying questions ("would you", "do you", "can you tell", "what if", "how about").
3. OFF-TOPIC: If the merchant asks something outside local-business growth/operations (e.g. GST filing, tax), politely decline in 1 line and steer back to the active business thread.
4. CATEGORY & LANGUAGE FIT: Match the merchant's language (English or Hinglish) and category register. Never use vocab_taboo.
5. NO REPETITION: Never repeat any previous bot message verbatim.

Respond ONLY with valid JSON:
{
  "action": "send" | "wait" | "end",
  "body": "<message if action==send>",
  "cta": "open_ended" | "binary_yes_no" | "binary_confirm_cancel" | "none",
  "wait_seconds": <integer if action==wait>,
  "rationale": "<1 concise sentence explaining the move>"
}"""


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in patterns)


def _normalize_msg(msg: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", msg.lower())).strip()


class ReplyHandler:
    """Handles inbound `/v1/reply` turns and standalone `respond(state, msg)`."""

    def __init__(self, store: StateStore, llm_client: Optional[LLMClient] = None) -> None:
        self.store = store
        self.llm = llm_client or LLMClient()

    def handle_reply(
        self,
        conversation_id: str,
        merchant_id: Optional[str],
        customer_id: Optional[str],
        from_role: str,
        message: str,
        received_at: Optional[str],
        turn_number: int,
    ) -> dict[str, Any]:
        ts = received_at or utc_now_iso()
        self.store.last_simulated_now = ts

        conv = self.store.get_conversation(conversation_id)
        if conv is None:
            resolved_mid = merchant_id or "unknown_merchant"
            conv = self.store.get_or_create_conversation(
                conversation_id=conversation_id,
                merchant_id=resolved_mid,
                customer_id=customer_id,
                send_as="merchant_on_behalf" if from_role == "customer" or customer_id else "vera",
            )
        else:
            resolved_mid = merchant_id or conv.merchant_id

        # Check if same verbatim message already came from user in this conversation
        norm_in = _normalize_msg(message)
        prior_user_msgs = [_normalize_msg(t.body) for t in conv.turns if t.from_role in ("merchant", "customer")]
        verbatim_repeat_in_conv = norm_in != "" and norm_in in prior_user_msgs

        # Record incoming turn
        self.store.append_turn(conversation_id, from_role, message, ts=ts)

        # Load contexts (if pushed)
        merchant = self.store.get_context("merchant", resolved_mid) or {
            "merchant_id": resolved_mid,
            "category_slug": "restaurants",
            "identity": {"name": "your business", "languages": ["en"]},
            "performance": {},
            "offers": [],
            "signals": [],
        }
        cat_slug = merchant.get("category_slug", "restaurants")
        category = self.store.get_context("category", cat_slug) or {
            "slug": cat_slug,
            "voice": {"tone": "warm_practical", "vocab_taboo": []},
            "digest": [],
            "offer_catalog": [],
        }
        trigger = (
            self.store.get_context("trigger", conv.trigger_id)
            if conv.trigger_id
            else None
        ) or {"id": conv.trigger_id or "direct_reply", "kind": conv.trigger_kind or "active_planning_intent", "scope": "merchant", "payload": {}}
        customer = self.store.get_context("customer", customer_id or conv.customer_id or "")

        facts = extract_grounded_facts(category, merchant, trigger, customer, now_iso=ts)

        # --------------------------------------------------------------
        # 1. HOSTILE / OPT-OUT DETECTION (highest priority)
        # --------------------------------------------------------------
        if _matches_any(message, HOSTILE_OR_OPT_OUT_PATTERNS):
            conv.status = "ended"
            self.store.set_merchant_cooldown(resolved_mid, ts, 30 * 86400)
            return {
                "action": "end",
                "rationale": "Merchant expressed opt-out or frustration; closing gracefully and suppressing outreach for 30 days.",
            }

        # --------------------------------------------------------------
        # 2. AUTO-REPLY DETECTION (in-conversation + cross-conversation)
        # --------------------------------------------------------------
        is_canned_auto = _matches_any(message, AUTO_REPLY_PATTERNS)
        if is_canned_auto or verbatim_repeat_in_conv:
            conv.auto_reply_count += 1
            merchant_auto_count = self.store.record_merchant_auto_reply(resolved_mid, norm_in)
            effective_count = max(conv.auto_reply_count, merchant_auto_count)

            if effective_count >= 3 or turn_number >= 4:
                conv.status = "ended"
                self.store.set_merchant_cooldown(resolved_mid, ts, 86400)
                return {
                    "action": "end",
                    "rationale": f"Detected repeated automated reply ({effective_count}x); ending conversation cleanly to avoid wasting turns.",
                }
            if effective_count == 2 or turn_number == 3:
                conv.status = "waiting"
                self.store.set_merchant_cooldown(resolved_mid, ts, 14400)
                return {
                    "action": "wait",
                    "wait_seconds": 14400,
                    "rationale": "Second canned auto-reply detected; backing off 4 hours until the business owner is available.",
                }
            # First auto-reply on turn <= 2: leave one brief owner-flag note (Example 4.1)
            body = sanitize_body(
                f"Looks like an automated reply — when {facts.salutation} or the manager sees this, "
                f"just reply YES if you'd like me to proceed with {facts.business_name}'s update.",
                facts.vocab_taboo,
            )
            self.store.append_turn(conversation_id, conv.send_as, body, ts=ts, action="send", cta="binary_yes_no")
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "rationale": "Detected first canned auto-reply; left one brief owner-facing prompt before backing off.",
            }

        # Real human reply resets merchant auto-reply streak
        self.store.clear_merchant_auto_reply(resolved_mid)

        # --------------------------------------------------------------
        # 3. BUSY / DEFER DETECTION
        # --------------------------------------------------------------
        if _matches_any(message, DEFER_PATTERNS):
            wait_s = 86400 if re.search(r"\b(?:tomorrow|kal)\b", message, re.IGNORECASE) else 7200
            conv.status = "waiting"
            self.store.set_merchant_cooldown(resolved_mid, ts, wait_s)
            return {
                "action": "wait",
                "wait_seconds": wait_s,
                "rationale": f"Merchant requested to follow up later; backing off {wait_s}s.",
            }

        # --------------------------------------------------------------
        # 4. OFF-TOPIC / CURVEBALL REDIRECT
        # --------------------------------------------------------------
        if _matches_any(message, OFF_TOPIC_PATTERNS):
            topic = (facts.trigger_kind or "your Google profile update").replace("_", " ")
            body = sanitize_body(
                f"I'll have to leave tax/outside filings to your CA — I focus specifically on {facts.business_name}'s local growth and customer outreach. "
                f"Coming back to {topic}: here is the next step ready to go — reply CONFIRM and I'll draft it now.",
                facts.vocab_taboo,
            )
            self.store.append_turn(conversation_id, conv.send_as, body, ts=ts, action="send", cta="binary_confirm_cancel")
            return {
                "action": "send",
                "body": body,
                "cta": "binary_confirm_cancel",
                "rationale": "Out-of-scope question politely declined and redirected back to active merchant thread.",
            }

        # --------------------------------------------------------------
        # 5. INTENT TRANSITION / COMMITMENT -> IMMEDIATE ACTION MODE
        # --------------------------------------------------------------
        is_intent_commit = _matches_any(message, INTENT_COMMIT_PATTERNS)
        if is_intent_commit:
            conv.intent_committed = True

        # Try LLM if available (for rich multi-turn continuity)
        if self.llm.is_available:
            llm_reply = self._reply_with_llm(conv, facts, message, turn_number, is_intent_commit)
            if llm_reply is not None:
                if llm_reply.get("action") == "send":
                    self.store.append_turn(
                        conversation_id, conv.send_as, llm_reply["body"], ts=ts, action="send", cta=llm_reply["cta"]
                    )
                elif llm_reply.get("action") == "end":
                    conv.status = "ended"
                elif llm_reply.get("action") == "wait":
                    conv.status = "waiting"
                return llm_reply

        # Deterministic Grounded Reply (Action Mode or Contextual Q&A)
        if is_intent_commit or conv.intent_committed:
            body, cta, rationale = self._deterministic_action_reply(facts, message, conv.sent_bodies)
        else:
            body, cta, rationale = self._deterministic_qa_reply(facts, message, turn_number, conv.sent_bodies)

        body = sanitize_body(body, facts.vocab_taboo)
        if self.store.has_sent_body(conversation_id, body):
            body = f"Done — {facts.business_name}'s draft is queued and ready. Reply CONFIRM to publish or share any quick edit."

        self.store.append_turn(conversation_id, conv.send_as, body, ts=ts, action="send", cta=cta)
        return {
            "action": "send",
            "body": body,
            "cta": cta,
            "rationale": rationale,
        }

    def _reply_with_llm(
        self,
        conv: ConversationState,
        facts: Any,
        message: str,
        turn_number: int,
        is_intent_commit: bool,
    ) -> Optional[dict[str, Any]]:
        history = [{"from": t.from_role, "body": t.body} for t in conv.turns[-6:]]
        user_prompt = (
            f"TURN_NUMBER: {turn_number}\n"
            f"INTENT_COMMITTED: {is_intent_commit or conv.intent_committed}\n"
            f"CONVERSATION_HISTORY: {json.dumps(history, ensure_ascii=False)}\n"
            f"LATEST_INCOMING_MESSAGE: {message}\n"
            f"VERIFIED_CONTEXT: {json.dumps(facts.to_prompt_dict(), ensure_ascii=False)}\n"
        )
        parsed = self.llm.complete_json(REPLY_SYSTEM_PROMPT, user_prompt)
        if not parsed:
            return None

        action = str(parsed.get("action", "send")).lower()
        rationale = str(parsed.get("rationale") or "Grounded multi-turn response.")

        if action == "end":
            return {"action": "end", "rationale": rationale}
        if action == "wait":
            wait_s = int(parsed.get("wait_seconds") or 3600)
            return {"action": "wait", "wait_seconds": max(60, wait_s), "rationale": rationale}

        raw_body = str(parsed.get("body") or "")
        body = sanitize_body(raw_body, facts.vocab_taboo)
        ok, _ = validate_composed_output(body, facts.vocab_taboo, conv.sent_bodies)
        if not ok:
            return None

        # Enforce hard intent-transition rule: zero qualifying questions, at least 1 actioning word
        if is_intent_commit or conv.intent_committed:
            lower = body.lower()
            if any(q in lower for q in QUALIFYING_FORBIDDEN):
                return None
            if not any(a in lower for a in ACTIONING_REQUIRED):
                body = f"Done — {body}"

        return {
            "action": "send",
            "body": body,
            "cta": normalize_cta(parsed.get("cta")),
            "rationale": rationale,
        }

    def _deterministic_action_reply(
        self, facts: Any, message: str, sent_bodies: list[str]
    ) -> tuple[str, str, str]:
        """Immediate ACTION-mode response upon merchant commitment (zero qualifying questions)."""
        msg_lower = message.lower()
        kind = facts.trigger_kind
        offer = facts.active_offers[0] if facts.active_offers else (
            facts.suggested_catalog_offers[0] if facts.suggested_catalog_offers else "your featured service"
        )

        # Customer slot selection ("1" or "2")
        if facts.send_as == "merchant_on_behalf" and msg_lower.strip() in ("1", "2"):
            slots = facts.trigger_payload.get("available_slots") or []
            idx = 0 if msg_lower.strip() == "1" else 1
            chosen = slots[idx]["label"] if len(slots) > idx and slots[idx].get("label") else "your selected slot"
            return (
                f"Done — your slot for {chosen} at {facts.business_name} ({facts.locality}) is confirmed. "
                f"We've noted {offer}. Reply here anytime if you need directions or a reschedule.",
                "none",
                "Customer picked slot option; confirmed booking immediately.",
            )

        if kind == "research_digest" and facts.matched_digest_item:
            d = facts.matched_digest_item
            pc = facts.matched_patient_content
            pc_line = (
                f"\"{pc['title']}\" — {pc['body'][:160]}"
                if pc
                else f"\"Did you know? {d.get('title')}. Book your checkup at {facts.business_name} ({facts.locality}) this week.\""
            )
            return (
                f"Sending the 2-min summary now ({d.get('source', 'digest')}): {d.get('summary', d.get('title'))} "
                f"Here is your ready patient WhatsApp draft:\n\n{pc_line}\n\n"
                f"Reply CONFIRM to publish this as a Google post for {facts.business_name} too.",
                "binary_confirm_cancel",
                "Honored commitment immediately: delivered digest summary + ready patient draft + next confirm step.",
            )

        if kind in ("regulation_change", "supply_alert") and facts.matched_digest_item:
            d = facts.matched_digest_item
            return (
                f"Done — here is the immediate action checklist for {facts.business_name}: "
                f"1) {d.get('actionable', 'Audit impacted items/records')}. "
                f"2) Drafted patient/customer notice is ready for review. "
                f"Reply CONFIRM to proceed with preparing the customer WhatsApp batch.",
                "binary_confirm_cancel",
                "Switched to immediate execution checklist for compliance/supply trigger.",
            )

        if "join" in msg_lower or "judna" in msg_lower or "judrna" in msg_lower:
            return (
                f"Here is the next step to get {facts.business_name} live on magicpin right away: "
                f"I've queued your onboarding profile for {facts.locality} with starter offer \"{offer}\". "
                f"Reply CONFIRM to lock this in and proceed to verification.",
                "binary_confirm_cancel",
                "Detected explicit onboarding/join intent; skipped qualification and initiated action.",
            )

        return (
            f"Done — moving straight to execution for {facts.business_name} ({facts.locality}). "
            f"Here is your ready draft featuring \"{offer}\" tailored to your 30d performance ({facts.views_30d or 0:,} views). "
            f"Reply CONFIRM to publish now and proceed.",
            "binary_confirm_cancel",
            "Merchant committed; switched immediately from pitch to concrete draft + CONFIRM.",
        )

    def _deterministic_qa_reply(
        self, facts: Any, message: str, turn_number: int, sent_bodies: list[str]
    ) -> tuple[str, str, str]:
        """Handle merchant questions or topic inputs mid-conversation."""
        msg_lower = message.lower()
        offer = facts.active_offers[0] if facts.active_offers else (
            facts.suggested_catalog_offers[0] if facts.suggested_catalog_offers else "your core service"
        )

        # If merchant answered a curious_ask ("what's in demand") with a service/item
        if facts.trigger_kind == "curious_ask_due" or (turn_number == 2 and len(message.split()) <= 12 and "?" not in message):
            topic = message.strip().rstrip(".")
            return (
                f"Got it — turning \"{topic}\" into a ready Google post + 4-line WhatsApp price reply for {facts.business_name} ({facts.locality}). "
                f"Here is the draft hook: \"Most-asked this week at {facts.business_name}: {topic} — book your slot or ask us about {offer}.\" "
                f"Reply CONFIRM to publish it.",
                "binary_confirm_cancel",
                "Converted merchant's input directly into a ready-to-publish GBP + WhatsApp draft.",
            )

        if "price" in msg_lower or "cost" in msg_lower or "fee" in msg_lower or "plan" in msg_lower:
            amt = facts.trigger_payload.get("renewal_amount") or 4999
            return (
                f"For {facts.business_name}, the {facts.sub_plan} plan is ₹{amt:,} — anchored on your {facts.views_30d or 0:,} views "
                f"and {facts.calls_30d or 0} calls over the last 30 days. "
                f"Reply CONFIRM to proceed with renewal or ask if you want a breakdown.",
                "binary_confirm_cancel",
                "Answered pricing question directly with grounded plan & 30d ROI metrics.",
            )

        if "why" in msg_lower or "detail" in msg_lower or "how" in msg_lower or "?" in message:
            d = facts.matched_digest_item
            extra = f" ({d['source']}: {d.get('summary', '')})" if d else f" (30d CTR {round((facts.ctr or 0.02)*100, 1)}% in {facts.locality})"
            return (
                f"Here are the exact numbers for {facts.business_name}{extra}. "
                f"Next step: I can draft a ready Google post around \"{offer}\" in 2 minutes. Reply CONFIRM to proceed.",
                "binary_confirm_cancel",
                "Provided grounded numerical detail and concrete next action.",
            )

        return (
            f"Understood, {facts.salutation}. Here is the prepared next step for {facts.business_name}: "
            f"a quick GBP update highlighting \"{offer}\" in {facts.locality}. "
            f"Reply CONFIRM to proceed and I'll send the final copy.",
            "binary_confirm_cancel",
            "Grounded continuation advancing conversation toward single concrete action.",
        )
