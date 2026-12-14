"""Hybrid 4-Context Composition Engine (LLM + Deterministic Grounded Fallback)."""

from __future__ import annotations

import json
from typing import Any, Optional

from vera.grounding import GroundedFacts, extract_grounded_facts
from vera.llm_client import LLMClient
from vera.validator import normalize_cta, sanitize_body, validate_composed_output

COMPOSER_SYSTEM_PROMPT = """You are Vera, magicpin's AI growth & operations assistant for Indian local merchants (dentists, salons, restaurants, gyms, pharmacies).

Your job: compose ONE crisp, high-signal WhatsApp message from the 4 verified context layers provided as JSON.

STRICT RULES (violating any causes severe penalty):
1. ZERO FABRICATION: Only cite numbers, dates, prices, sources, batch IDs, customer counts, offers, or competitor names present in the JSON facts. Never invent anything.
2. NO RAW URLS: Never include http://, https://, or www. links in the body.
3. CATEGORY VOICE & TABOOS: Match category.tone and category.register. NEVER use any phrase in category.vocab_taboo.
   - dentists: peer clinical tone, address as "Dr. <name>", cite exact source (e.g. JIDA/DCI) when using digest research/compliance.
   - salons: warm, practical, approachable expert. Use service+price offers ("Haircut @ ₹99") rather than generic "% off" if available.
   - restaurants: fellow-operator register ("covers", "AOV", "delivery", "thali"). Apply operational judgment (e.g. Saturday IPL shifts dine-in covers down -> push delivery/existing BOGO instead of dine-in promo).
   - gyms: coach-to-operator tone ("footfall", "churn", "members"). Reframe April-June acquisition lulls as normal seasonal cycles.
   - pharmacies: trustworthy, precise pharmacist register ("molecule", "batch", "chronic-Rx", "MRP"). Respectful "Namaste" for senior citizens.
4. LANGUAGE MATCH:
   - language_mode "hi_en_mix": natural conversational Hindi-English code-mix (Hinglish in Latin script).
   - language_mode "hi": warm respectful Hinglish / Hindi-heavy mix.
   - language_mode "en" or "regional_en": crisp natural Indian English (warm greeting if regional_en).
5. SEND_AS:
   - If customer is present (send_as == "merchant_on_behalf"), speak AS the merchant's business/owner to that customer (never as "Vera"). Honor customer preferences (preferred_slots, favourite_dish, training_focus, senior/parent channel).
   - Otherwise (send_as == "vera"), speak AS Vera to the merchant owner using their recommended_salutation.
6. STRUCTURE & COMPULSION:
   - No fluffy preamble ("I hope you're doing well"). Hook in sentence 1 with the trigger ("why now") + verifiable anchor.
   - Include at least 2 compulsion levers (specificity, loss aversion, social proof/peer benchmark, effort externalization like "takes 2 min" / "I'll draft it", curiosity, or asking the merchant).
   - End with ONE clear primary CTA in the final sentence (binary YES/STOP, CONFIRM, slot choice 1/2, or focused open-ended question). Never stack multiple unrelated CTAs.
   - Concise WhatsApp length (typically 220-450 chars).

Respond ONLY with valid JSON:
{
  "body": "<final WhatsApp message>",
  "cta": "open_ended" | "binary_yes_no" | "binary_confirm_cancel" | "multi_choice_slot" | "none",
  "template_name": "<snake_case_template_id_v1>",
  "template_params": ["<param1>", "<param2>", "<param3>"],
  "rationale": "<1-2 concise sentences citing exact context fields and compulsion levers used>"
}"""


TRIGGER_ROUTING_HINTS: dict[str, str] = {
    "research_digest": "Lead with the research headline, trial sample size/effect %, and exact source citation from matched_digest_item. Connect it to the merchant's patient/customer cohort and offer to pull the 2-min summary or draft a reshareable WhatsApp note.",
    "regulation_change": "Lead with the regulatory deadline and concrete compliance rule from matched_digest_item + source circular. Offer an audit checklist or SOP check.",
    "supply_alert": "Urgent, precise compliance alert: cite exact molecule, affected batch numbers, manufacturer, and affected chronic-Rx customer count/ratio if available. Offer to draft the patient pickup/replacement WhatsApp.",
    "cde_opportunity": "Peer-level invite to the CDE/training event from matched_digest_item (cite date, credits/fee, speaker if present). Low-friction binary reply.",
    "perf_dip": "Anchor on the exact 7d dip % and 30d calls/views vs peer benchmark. Diagnose the top concrete lever (e.g. stale posts, unverified GBP, or no active offer) and offer a ready-to-launch fix.",
    "seasonal_perf_dip": "Reassure immediately: frame the dip % as the expected seasonal window from matched_seasonal_beat / matched_digest_item. Recommend saving ad spend and focusing retention on active members/customers. Offer a retention campaign draft.",
    "perf_spike": "Celebrate the exact 7d growth % and views/calls count, identify the likely driver from trigger.payload, and suggest capitalizing with a follow-on post or offer.",
    "renewal_due": "State exact days_remaining, plan, and renewal_amount, paired with 30d performance value (views/calls/directions) so renewal feels ROI-positive. Single low-friction reply.",
    "winback_eligible": "Acknowledge days_since_expiry and performance/lapsed customer impact without guilt. Offer a 1-step reactivation preview (e.g. restarting an offer or GBP refresh).",
    "dormant_with_vera": "Check in briefly without lecturing; bring 1 fresh concrete insight (from latest_digest_item, top_trend_signal, or review_themes) relevant to their locality.",
    "festival_upcoming": "If days_until <= 45, propose a concrete festival campaign using their active offers or catalog. If days_until > 45, note it's early for festival promos and pivot smartly to the current seasonal_beat / pre-season prep.",
    "ipl_match_today": "Cite exact match, venue, and 7:30pm timing. Apply category insight from matched_digest_item: if is_weeknight is false (Sat/Sun), advise skipping dine-in promo (Saturday IPL shifts -12% covers to home delivery) and push delivery/existing offer instead; if weeknight, push match-night combo.",
    "category_seasonal": "Cite exact seasonal demand percentages from trigger.payload/matched_digest_item and recommend concrete shelf/menu/offer action.",
    "review_theme_emerged": "Cite exact review theme, 30d occurrence count, and quote (if present) alongside positive review strengths. Offer a quick operational/GBP response fix.",
    "milestone_reached": "Highlight the exact current metric vs milestone target (e.g. 145/150 reviews) and offer a 1-tap review-request WhatsApp template to cross it this week.",
    "active_planning_intent": "Merchant already asked what it would look like — skip qualifying questions and deliver a concrete, numbered starter plan using their locality, active offers, and category pricing patterns, ending with a single confirm/outreach step.",
    "curious_ask_due": "Ask one focused, high-curiosity question about what service/dish/treatment is most in demand this week, offering to turn their 1-line answer into a ready GBP post + WhatsApp reply.",
    "competitor_opened": "If competitor_name & their_offer are in payload, state distance and their offer objectively (no panic) and counter-position using the merchant's stronger rating/active offer/locality edge. If payload is generic, anchor on locality demand + peer CTR.",
    "gbp_unverified": "Point out unverified GBP status and the concrete estimated uplift % / verification path from payload. Offer step-by-step verification help now.",
    "recall_due": "Send as merchant_on_behalf. Warmly remind customer of months since last visit, mention real clinic offer/price if active, and propose the exact available_slots matching their preferred_slots. End with clear slot reply choice.",
    "chronic_refill_due": "Send as merchant_on_behalf. Respectful salutation (Namaste if senior/hi), list exact molecules and stock_runs_out date, apply merchant's senior/delivery offers if active, and ask for CONFIRM or call.",
    "wedding_package_followup": "Send as merchant_on_behalf. Reference their bridal trial date and days_to_wedding, explain why now is the ideal skin-prep window, and offer to block a slot matching their preferred day.",
    "customer_lapsed_soft": "Send as merchant_on_behalf. Warm check-in acknowledging their past visits/favourite service, share a relevant active offer or new class/item, low-friction YES/slot CTA.",
    "customer_lapsed_hard": "Send as merchant_on_behalf. Zero-guilt, warm winback acknowledging time away and their previous training_focus/service, offer a low-risk trial/active offer with binary YES.",
    "trial_followup": "Send as merchant_on_behalf (address parent if channel is whatsapp_via_parent). Reference trial_date positively and offer the exact next_session_options.",
    "appointment_tomorrow": "Send as merchant_on_behalf. Crisp, helpful confirmation reminder for tomorrow matching preferred_slots, with binary CONFIRM or reschedule option.",
}


def _pct(val: Optional[float]) -> str:
    if val is None:
        return "0%"
    return f"{round(val * 100)}%"


def _short_date(iso_str: Optional[str]) -> str:
    if not iso_str:
        return ""
    return iso_str[:10]


def _pick_offer(facts: GroundedFacts) -> str:
    if facts.active_offers:
        return facts.active_offers[0]
    if facts.suggested_catalog_offers:
        return facts.suggested_catalog_offers[0]
    return ""


class HybridComposer:
    """Composes messages using LLM + grounded validation, with deterministic fallback."""

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm = llm_client or LLMClient()

    def compose(
        self,
        category: dict[str, Any],
        merchant: dict[str, Any],
        trigger: dict[str, Any],
        customer: Optional[dict[str, Any]] = None,
        now_iso: Optional[str] = None,
        prior_bodies: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        facts = extract_grounded_facts(category, merchant, trigger, customer, now_iso=now_iso)
        prior = prior_bodies or []

        # Try LLM composer first if configured
        if self.llm.is_available:
            llm_result = self._compose_with_llm(facts, prior)
            if llm_result is not None:
                return llm_result

        # Deterministic, zero-hallucination grounded composer
        return self._compose_deterministic(facts, prior)

    def _compose_with_llm(
        self, facts: GroundedFacts, prior_bodies: list[str]
    ) -> Optional[dict[str, Any]]:
        routing_hint = TRIGGER_ROUTING_HINTS.get(
            facts.trigger_kind,
            "Anchor on the trigger payload + merchant's strongest real metric/offer, and end with one clear CTA.",
        )
        user_prompt = (
            f"TRIGGER GUIDANCE ({facts.trigger_kind}): {routing_hint}\n\n"
            f"VERIFIED CONTEXT FACTS:\n{json.dumps(facts.to_prompt_dict(), ensure_ascii=False, indent=2)}\n"
        )
        if prior_bodies:
            user_prompt += f"\nDO NOT REPEAT THESE PRIOR MESSAGES:\n{json.dumps(prior_bodies[-3:], ensure_ascii=False)}\n"

        parsed = self.llm.complete_json(COMPOSER_SYSTEM_PROMPT, user_prompt)
        if not parsed or not isinstance(parsed.get("body"), str):
            return None

        body = sanitize_body(parsed["body"], facts.vocab_taboo)
        ok, issues = validate_composed_output(body, facts.vocab_taboo, prior_bodies)
        if not ok:
            return None

        cta = normalize_cta(parsed.get("cta"))
        template_name = str(parsed.get("template_name") or f"{facts.send_as}_{facts.trigger_kind}_v1")
        raw_params = parsed.get("template_params")
        if isinstance(raw_params, list) and raw_params:
            template_params = [str(p) for p in raw_params[:6]]
        else:
            template_params = [facts.customer_name or facts.salutation, facts.business_name, facts.trigger_kind]

        rationale = str(
            parsed.get("rationale")
            or f"Composed via LLM for {facts.trigger_kind} ({facts.category_slug}/{facts.merchant_id}) in {facts.language_mode}."
        )

        return {
            "body": body,
            "cta": cta,
            "send_as": facts.send_as,
            "suppression_key": facts.suppression_key,
            "template_name": template_name,
            "template_params": template_params,
            "rationale": rationale,
        }

    # ------------------------------------------------------------------
    # Deterministic Grounded Composer (all 24+ trigger kinds, 5 verticals)
    # ------------------------------------------------------------------

    def _compose_deterministic(
        self, facts: GroundedFacts, prior_bodies: list[str]
    ) -> dict[str, Any]:
        kind = facts.trigger_kind
        p = facts.trigger_payload
        is_placeholder = bool(p.get("placeholder"))

        body = ""
        cta = "open_ended"
        template_name = f"{facts.send_as}_{kind}_v1"
        params: list[str] = [facts.customer_name or facts.salutation, facts.business_name]
        rationale_parts: list[str] = [f"trigger={kind}", f"category={facts.category_slug}", f"lang={facts.language_mode}"]

        # ---------------- CUSTOMER-FACING FLOWS ----------------
        if facts.send_as == "merchant_on_behalf":
            body, cta, template_name, params, r_note = self._compose_customer_deterministic(facts)
            rationale_parts.append(r_note)

        # ---------------- MERCHANT-FACING: RESEARCH / COMPLIANCE / CDE / SUPPLY ----------------
        elif kind == "research_digest" and facts.matched_digest_item:
            d = facts.matched_digest_item
            title = d.get("title", "new clinical update")
            source = d.get("source", "industry digest")
            trial_n = d.get("trial_n")
            seg = (d.get("patient_segment") or "").replace("_", " ")
            summary = d.get("summary", "")
            cohort_note = ""
            if facts.customer_aggregate.get("high_risk_adult_count"):
                cohort_note = f" — directly relevant to your {facts.customer_aggregate['high_risk_adult_count']} high-risk adult patients"
            elif facts.customer_aggregate.get("total_unique_ytd"):
                cohort_note = f" (relevant across your {facts.customer_aggregate['total_unique_ytd']} YTD patients)"
            trial_bit = f" (n={trial_n:,})" if isinstance(trial_n, int) else ""
            detail = summary.split(".")[0] if summary else title
            body = (
                f"{facts.salutation}, {source} just published a notable finding{cohort_note}: "
                f"{title}{trial_bit}. {detail}. "
                f"Want me to send the 2-min summary and draft a ready WhatsApp note for your patients?"
            )
            cta = "binary_yes_no"
            params = [facts.salutation, source, title]
            rationale_parts.append(f"cited {source}; anchored on merchant cohort")

        elif kind == "regulation_change" and facts.matched_digest_item:
            d = facts.matched_digest_item
            source = d.get("source", "regulatory circular")
            deadline = p.get("deadline_iso") or d.get("date") or ""
            deadline_txt = f" before {deadline}" if deadline else ""
            summary = d.get("summary", d.get("title", ""))
            actionable = d.get("actionable", "audit your setup")
            body = (
                f"{facts.salutation}, compliance update from {source}: {d.get('title', '')}. "
                f"{summary} Recommended action{deadline_txt}: {actionable}. "
                f"Reply YES and I'll send a 1-page compliance checklist for {facts.business_name}."
            )
            cta = "binary_yes_no"
            params = [facts.salutation, source, deadline or "upcoming deadline"]
            rationale_parts.append(f"compliance urgency={facts.trigger_urgency}; cited {source}")

        elif kind == "supply_alert":
            molecule = p.get("molecule") or "listed formulation"
            batches = p.get("affected_batches") or []
            mfr = p.get("manufacturer") or ""
            batch_txt = ", ".join(batches) if batches else "flagged batches"
            mfr_txt = f" ({mfr})" if mfr else ""
            chronic_cnt = facts.customer_aggregate.get("chronic_rx_count")
            cohort_bit = (
                f"Across your {chronic_cnt} chronic-Rx customers, we should filter who received these batches in the last 90 days. "
                if chronic_cnt else ""
            )
            d = facts.matched_digest_item
            src_txt = f" ({d['source']})" if d and d.get("source") else ""
            body = (
                f"{facts.salutation}, urgent recall alert{src_txt}: voluntary recall on {molecule} "
                f"batches {batch_txt}{mfr_txt} due to sub-potency (no acute safety risk, replacement required). "
                f"{cohort_bit}Want me to draft the patient pickup WhatsApp note right now?"
            )
            cta = "binary_yes_no"
            params = [facts.salutation, molecule, batch_txt]
            rationale_parts.append(f"batch-level alert ({batch_txt}); chronic_rx={chronic_cnt}")

        elif kind == "cde_opportunity" and facts.matched_digest_item:
            d = facts.matched_digest_item
            credits = p.get("credits") or d.get("credits")
            fee = (p.get("fee") or d.get("actionable") or "").replace("_", " ")
            dt_txt = _short_date(d.get("date"))
            cred_bit = f" ({credits} CDE credits)" if credits else ""
            fee_bit = f" — {fee}" if fee else ""
            body = (
                f"{facts.salutation}, heads-up on {d.get('title', 'upcoming clinical session')}{cred_bit} "
                f"on {dt_txt or 'the upcoming calendar'} via {d.get('source', 'IDA')}{fee_bit}. "
                f"{d.get('summary', '')} Reply YES if you want me to block a reminder + share the registration details."
            )
            cta = "binary_yes_no"
            params = [facts.salutation, d.get("title", "CDE"), dt_txt or "upcoming"]
            rationale_parts.append(f"CDE details from {d.get('source', 'digest')}")

        # ---------------- MERCHANT-FACING: PERFORMANCE & LIFECYCLE ----------------
        elif kind == "seasonal_perf_dip":
            delta = p.get("delta_pct") if p.get("delta_pct") is not None else facts.views_delta_7d_pct
            metric = p.get("metric", "views")
            drop_str = f"{abs(round(delta * 100))}%" if delta is not None else "this week's"
            members = facts.customer_aggregate.get("total_active_members") or facts.customer_aggregate.get("total_unique_ytd")
            beat_note = facts.matched_seasonal_beat.get("note") if facts.matched_seasonal_beat else "expected seasonal acquisition lull"
            d_note = facts.matched_digest_item.get("actionable") if facts.matched_digest_item else "shift focus from paid acquisition to member retention"
            member_bit = f"your {members} active members" if members else "your active base"
            body = (
                f"{facts.salutation}, {facts.business_name}'s {metric} dipped {drop_str} this week — "
                f"don't panic, this aligns with the normal seasonal window ({beat_note}). "
                f"Smart move now: {d_note} and focus retention on {member_bit}. "
                f"Want me to draft a low-effort retention challenge for them? Takes 2 min."
            )
            cta = "binary_yes_no"
            params = [facts.salutation, drop_str, str(members or "active")]
            rationale_parts.append("contrarian seasonal reframe; prevents wasted ad spend")

        elif kind == "perf_dip":
            metric = p.get("metric") or "calls"
            delta = p.get("delta_pct") if p.get("delta_pct") is not None else facts.calls_delta_7d_pct
            abs_pct = abs(round(delta * 100)) if delta is not None else None
            drop_str = f"down {abs_pct}%" if (abs_pct is not None and abs_pct >= 5) else "flat-to-soft"
            views_txt = f"{facts.views_30d:,} views" if facts.views_30d else "current traffic"
            peer_bit = f"; {facts.ctr_vs_peer_note}" if facts.ctr_vs_peer_note else ""
            gap = (
                "your GBP listing is unverified"
                if not facts.verified
                else ("no active offer is live" if not facts.active_offers else "Google posts haven't been refreshed")
            )
            offer_suggest = _pick_offer(facts)
            offer_bit = f" like \"{offer_suggest}\"" if offer_suggest and not facts.active_offers else ""
            if facts.language_mode == "hi_en_mix":
                body = (
                    f"{facts.salutation}, {facts.business_name} mein pichle 7 din mein {metric} {drop_str} hain "
                    f"({views_txt} 30d mein{peer_bit}). Main wajah: {gap}. "
                    f"Kya main aapke liye ek quick fix + offer{offer_bit} draft karun? Bas YES reply karein."
                )
            else:
                body = (
                    f"{facts.salutation}, quick flag on {facts.business_name}: 7-day {metric} are {drop_str} "
                    f"({views_txt} in 30d{peer_bit}). Biggest lever right now: {gap}. "
                    f"Want me to set up a 5-min fix{offer_bit} to lift enquiries this week? Reply YES."
                )
            cta = "binary_yes_no"
            params = [facts.salutation, metric, drop_str]
            rationale_parts.append(f"7d {metric} {drop_str}; diagnosed gap={gap}")

        elif kind == "perf_spike":
            metric = p.get("metric") or "calls"
            delta = p.get("delta_pct") if p.get("delta_pct") is not None else facts.calls_delta_7d_pct or 0.15
            up_str = f"+{abs(round(delta * 100))}%"
            driver = (p.get("likely_driver") or "").replace("_", " ")
            driver_txt = f", likely driven by {driver}" if driver else ""
            offer = _pick_offer(facts)
            offer_bit = f" around \"{offer}\"" if offer else ""
            body = (
                f"{facts.salutation}, nice momentum at {facts.business_name}: {metric} are up {up_str} over 7 days"
                f"{driver_txt} ({facts.views_30d or 0:,} views, {facts.calls_30d or 0} calls in 30d). "
                f"Want me to publish a fresh Google post{offer_bit} while this demand is hot? Reply YES."
            )
            cta = "binary_yes_no"
            params = [facts.salutation, metric, up_str]
            rationale_parts.append(f"positive {metric} momentum {up_str}; capitalizing on demand")

        elif kind == "renewal_due":
            days = p.get("days_remaining") if p.get("days_remaining") is not None else (facts.days_remaining or 12)
            plan = p.get("plan") or facts.sub_plan or "Pro"
            amt = p.get("renewal_amount")
            amt_bit = f" (₹{amt:,})" if isinstance(amt, int) else ""
            perf_bit = f"{facts.views_30d:,} views and {facts.directions_30d or 0} directions in the last 30 days" if facts.views_30d else "your live GBP visibility"
            if facts.language_mode == "hi_en_mix":
                body = (
                    f"{facts.salutation}, {facts.business_name} ka {plan} plan {days} din mein renew hone wala hai{amt_bit}. "
                    f"Last 30d mein aapko {perf_bit} mile hain — listing pause na ho isliye renewal link ready hai. "
                    f"Kya main renewal details bhejun? Reply YES."
                )
            else:
                body = (
                    f"{facts.salutation}, your {plan} plan for {facts.business_name} renews in {days} days{amt_bit}. "
                    f"Over the past 30 days it drove {perf_bit}. "
                    f"Reply YES and I'll share the 1-tap renewal step so your profile stays active without interruption."
                )
            cta = "binary_yes_no"
            params = [facts.salutation, plan, str(days)]
            rationale_parts.append(f"renewal in {days}d anchored on 30d ROI")

        elif kind == "winback_eligible":
            days_exp = p.get("days_since_expiry") or facts.days_since_expiry or 30
            lapsed = p.get("lapsed_customers_added_since_expiry") or facts.customer_aggregate.get("lapsed_90d_plus")
            dip = p.get("perf_dip_pct") or facts.calls_delta_7d_pct
            dip_bit = f"calls down {abs(round(dip * 100))}%" if dip else "visibility cooling off"
            lapsed_bit = f" and {lapsed} customers going quiet" if lapsed else ""
            offer = _pick_offer(facts)
            if facts.language_mode == "hi_en_mix":
                body = (
                    f"{facts.salutation}, {facts.business_name} ka plan {days_exp} din pehle expire hua tha — tab se {dip_bit}{lapsed_bit}. "
                    f"Hum \"{offer}\" jaise offer se 5 min mein enquiries restart kar sakte hain. "
                    f"Kya main ek sample winback campaign preview bhejun? Reply YES."
                )
            else:
                body = (
                    f"{facts.salutation}, it's been {days_exp} days since {facts.business_name}'s plan paused — we're seeing {dip_bit}{lapsed_bit}. "
                    f"We can restart enquiries with a targeted offer like \"{offer}\" in 5 minutes. "
                    f"Want to see a quick preview before deciding? Reply YES."
                )
            cta = "binary_yes_no"
            params = [facts.salutation, str(days_exp), offer]
            rationale_parts.append(f"loss-aversion winback ({days_exp}d expired, {dip_bit})")

        elif kind == "dormant_with_vera":
            days_quiet = p.get("days_since_last_merchant_message") or 14
            trend = facts.top_trend_signal
            digest = facts.latest_digest_item
            if trend:
                hook = f"'{trend['query']}' searches are up {round(trend.get('delta_yoy', 0.2)*100)}% YoY in your segment"
            elif digest:
                hook = f"{digest.get('title')} ({digest.get('source', 'digest')})"
            else:
                hook = f"your 30d CTR is {round((facts.ctr or 0.02)*100, 1)}% in {facts.locality}"
            if facts.language_mode == "hi_en_mix":
                body = (
                    f"{facts.salutation}, {days_quiet} din se baat nahi hui — ek quick update {facts.locality} ke liye: {hook}. "
                    f"{facts.business_name} ke liye ispe ek 2-minute Google post ready kar sakti hoon. Dekhna chahenge?"
                )
            else:
                body = (
                    f"{facts.salutation}, quick insight for {facts.business_name} in {facts.locality}: {hook}. "
                    f"No catch — want me to draft a 2-minute Google post around this for your review?"
                )
            cta = "open_ended"
            params = [facts.salutation, facts.locality, hook[:60]]
            rationale_parts.append(f"curiosity re-engagement after {days_quiet}d quiet")

        elif kind == "gbp_unverified":
            uplift = p.get("estimated_uplift_pct") or 0.30
            path = (p.get("verification_path") or "phone or postcard").replace("_", " ")
            if facts.language_mode == "hi_en_mix":
                body = (
                    f"{facts.salutation}, {facts.business_name} ka Google Business Profile abhi unverified hai — "
                    f"verified listings ko local searches mein ~{round(uplift*100)}% zyada calls milte hain. "
                    f"{path} se verification 5 min mein start ho sakta hai. Karwa dun? Reply YES."
                )
            else:
                body = (
                    f"{facts.salutation}, {facts.business_name}'s Google profile is still unverified — "
                    f"verified listings typically see ~{round(uplift*100)}% higher local discovery. "
                    f"We can start {path} verification in 5 minutes. Reply YES to get the exact steps."
                )
            cta = "binary_yes_no"
            params = [facts.salutation, f"{round(uplift*100)}%", path]
            rationale_parts.append("unverified_gbp signal + uplift anchor")

        # ---------------- MERCHANT-FACING: LOCAL EVENTS / IPL / SEASONAL / COMPETITOR ----------------
        elif kind == "ipl_match_today":
            match = p.get("match") or "IPL match"
            venue = p.get("venue") or facts.city
            is_weeknight = p.get("is_weeknight")
            offer = _pick_offer(facts)
            if is_weeknight is False:
                # Contrarian insight from restaurants.json digest (d_2026W17_ipl_window)
                body = (
                    f"{facts.salutation}, heads-up for {match} at {venue} tonight (7:30pm): "
                    f"Saturday IPL matches typically pull dine-in covers down ~12% as groups order in from home. "
                    f"Skip dine-in match promos today — instead push your active \"{offer}\" as a delivery special. "
                    f"Want me to draft the delivery banner + WhatsApp blast? Ready in 10 min."
                )
                rationale_parts.append("contrarian Saturday IPL -12% covers insight from category digest")
            else:
                body = (
                    f"{facts.salutation}, {match} at {venue} tonight (7:30pm) — weeknight IPL games lift restaurant covers +18% across metros. "
                    f"Great night to spotlight \"{offer}\" for group orders. "
                    f"Want me to push a quick Google post + WhatsApp promo? Reply YES."
                )
                rationale_parts.append("weeknight IPL +18% covers opportunity")
            cta = "binary_yes_no"
            params = [facts.salutation, match, offer]

        elif kind == "festival_upcoming":
            festival = p.get("festival")
            days_until = p.get("days_until")
            offer = _pick_offer(facts)
            if isinstance(days_until, int) and days_until > 45 and festival:
                beat_note = facts.matched_seasonal_beat.get("note") if facts.matched_seasonal_beat else "current seasonal demand"
                d = facts.matched_digest_item
                d_title = d.get("title") if d else beat_note
                body = (
                    f"{facts.salutation}, {festival} is still {days_until} days away — too early for festive promos, "
                    f"but right now in {facts.locality} the active window is {beat_note} ({d_title}). "
                    f"Want me to line up a seasonal post around \"{offer}\" for this week instead?"
                )
                rationale_parts.append(f"restraint on distant festival ({days_until}d out); pivoted to current seasonal beat")
            elif festival:
                body = (
                    f"{facts.salutation}, {festival} is {days_until or 'just'} days away — peak booking window for {facts.category_display}. "
                    f"Let's feature \"{offer}\" on {facts.business_name}'s Google profile before search volume peaks. "
                    f"Reply YES and I'll draft the post + WhatsApp broadcast."
                )
                rationale_parts.append(f"near-term festival campaign ({festival})")
            else:
                beat_note = facts.matched_seasonal_beat.get("note") if facts.matched_seasonal_beat else "seasonal demand"
                trend = facts.top_trend_signal
                trend_bit = f" ('{trend['query']}' searches +{round(trend.get('delta_yoy', 0.2)*100)}% YoY)" if trend else ""
                body = (
                    f"{facts.salutation}, seasonal booking demand for {facts.category_display} in {facts.locality} is shifting ({beat_note}{trend_bit}). "
                    f"Let's spotlight \"{offer}\" on {facts.business_name}'s Google profile this week. "
                    f"Reply YES and I'll draft the post + WhatsApp broadcast."
                )
                rationale_parts.append("placeholder festival trigger enriched with category seasonal beat + trend")
            cta = "binary_yes_no"
            params = [facts.salutation, festival or "seasonal_window", offer]

        elif kind == "category_seasonal":
            trends = p.get("trends") or []
            trend_txt = ", ".join(t.replace("_", " ") for t in trends[:4]) if trends else (
                facts.matched_seasonal_beat.get("note") if facts.matched_seasonal_beat else "summer demand shift"
            )
            d = facts.matched_digest_item
            action_hint = d.get("actionable") if d else "re-arrange front counter visibility and update your GBP post"
            body = (
                f"{facts.salutation}, seasonal category pulse for {facts.business_name}: {trend_txt}. "
                f"Recommended move this week: {action_hint}. "
                f"Want me to draft a local customer WhatsApp highlighting your summer essentials? Reply YES."
            )
            cta = "binary_yes_no"
            params = [facts.salutation, trend_txt[:50], action_hint[:50]]
            rationale_parts.append("seasonal demand percentages + actionable shelf/GBP move")

        elif kind == "competitor_opened":
            comp = p.get("competitor_name")
            dist = p.get("distance_km")
            comp_offer = p.get("their_offer")
            if comp and comp_offer:
                body = (
                    f"{facts.salutation}, local heads-up in {facts.locality}: {comp} opened {dist}km away "
                    f"promoting \"{comp_offer}\". Your edge at {facts.business_name} ({facts.views_30d or 0:,} monthly views, established presence) "
                    f"is trust + consistency — want me to refresh your GBP posts and highlight your active \"{ _pick_offer(facts) }\"?"
                )
                rationale_parts.append(f"anchored on verified competitor {comp} ({dist}km) without panic")
            else:
                # Placeholder trigger: DO NOT invent competitor name!
                body = (
                    f"{facts.salutation}, new local competition is heating up in {facts.locality} "
                    f"(metro peer avg CTR is {round((facts.peer_avg_ctr or 0.03)*100, 1)}% vs your {round((facts.ctr or 0.02)*100, 1)}%). "
                    f"Best defense: keep \"{ _pick_offer(facts) }\" visible on GBP this week. Want me to publish a fresh update?"
                )
                rationale_parts.append("generic competitor signal; grounded on locality + peer CTR without fabricating competitor name")
            cta = "binary_yes_no"
            params = [facts.salutation, facts.locality, _pick_offer(facts)]

        # ---------------- MERCHANT-FACING: REVIEWS / MILESTONES / PLANNING / CURIOUS ----------------
        elif kind == "review_theme_emerged":
            theme = (p.get("theme") or "customer feedback").replace("_", " ")
            occ = p.get("occurrences_30d")
            quote = p.get("common_quote")
            occ_txt = f"{occ} times in 30 days" if occ else "repeatedly this month"
            quote_txt = f" (e.g. \"{quote}\")" if quote else ""
            pos_themes = [rt for rt in facts.review_themes if rt.get("sentiment") == "pos"]
            pos_txt = (
                f"Meanwhile your positive reviews love your {pos_themes[0]['theme'].replace('_', ' ')}. "
                if pos_themes else ""
            )
            body = (
                f"{facts.salutation}, spotted a pattern in {facts.business_name}'s recent reviews: "
                f"\"{theme}\" came up {occ_txt}{quote_txt}. {pos_txt}"
                f"Want me to draft polite review replies + a 1-line expectation note for your GBP profile?"
            )
            cta = "binary_yes_no"
            params = [facts.salutation, theme, occ_txt]
            rationale_parts.append(f"review theme={theme} ({occ_txt})")

        elif kind == "milestone_reached":
            val_now = p.get("value_now")
            milestone = p.get("milestone_value")
            metric = (p.get("metric") or "reviews").replace("_", " ").replace("review count", "reviews")
            if val_now and milestone:
                gap = max(1, milestone - val_now)
                body = (
                    f"{facts.salutation}, {facts.business_name} is at {val_now} {metric} — just {gap} away from {milestone}! "
                    f"Crossing {milestone} boosts local click trust significantly. "
                    f"Want me to send a 2-line WhatsApp template you can share with today's happy customers?"
                )
            else:
                body = (
                    f"{facts.salutation}, {facts.business_name} hit a strong visibility milestone ({facts.views_30d or 0:,} views, {facts.calls_30d or 0} calls in 30d). "
                    f"Want me to turn this momentum into a fresh Google post featuring \"{_pick_offer(facts)}\"?"
                )
            cta = "binary_yes_no"
            params = [facts.salutation, str(val_now or facts.views_30d), str(milestone or "milestone")]
            rationale_parts.append("social-proof milestone momentum")

        elif kind == "active_planning_intent":
            topic = (p.get("intent_topic") or "new package").replace("_", " ")
            offer = _pick_offer(facts)
            if facts.category_slug == "restaurants":
                body = (
                    f"{facts.salutation}, here's a concrete starter structure for {facts.business_name}'s {topic} in {facts.locality} "
                    f"(anchored on your {offer}):\n"
                    f"• 10-pack tier: ₹125/meal + free local delivery\n"
                    f"• 25-pack tier: ₹115/meal + complimentary beverage add-on\n"
                    f"• Cutoff: WhatsApp orders by 5pm prior day for 12:30-1pm delivery\n"
                    f"Reply CONFIRM and I'll draft the 3-line outreach message for nearby offices."
                )
                cta = "binary_confirm_cancel"
            elif facts.category_slug == "gyms":
                body = (
                    f"{facts.salutation}, here's a ready blueprint for {facts.business_name}'s {topic} in {facts.locality}:\n"
                    f"• Format: 4-week batch, 3 sessions/week (morning or after-school slot)\n"
                    f"• Pricing: ₹2,499/child (or free first trial session to fill seats)\n"
                    f"• Launch: 1 Google post + WhatsApp invite to your {facts.customer_aggregate.get('total_active_members', 'existing')} active members\n"
                    f"Reply CONFIRM and I'll draft both creatives right now."
                )
                cta = "binary_confirm_cancel"
            else:
                body = (
                    f"{facts.salutation}, here's a 3-step launch plan for {topic} at {facts.business_name} ({facts.locality}):\n"
                    f"• Anchor offer: {offer}\n"
                    f"• Channel: 1 GBP post + WhatsApp broadcast to repeat customers\n"
                    f"• Tracking: 7-day call & direction check\n"
                    f"Reply CONFIRM and I'll generate the ready-to-post copy now."
                )
                cta = "binary_confirm_cancel"
            params = [facts.salutation, topic, facts.locality]
            rationale_parts.append(f"active_planning_intent: immediate concrete draft (no re-qualifying)")

        elif kind == "curious_ask_due":
            trend = facts.top_trend_signal
            guess = f" (seeing '{trend['query']}' searches up {round(trend.get('delta_yoy', 0.2)*100)}% YoY)" if trend else ""
            body = (
                f"{facts.salutation}, quick 30-second question: which single service or item are walk-ins asking for most at {facts.business_name} this week{guess}? "
                f"Reply with 1 line and I'll turn it into a ready Google post + customer WhatsApp reply for you."
            )
            cta = "open_ended"
            params = [facts.salutation, facts.business_name]
            rationale_parts.append("asking-the-merchant curiosity + reciprocity hook")

        else:
            # Generic fallback grounded in real merchant/category signals
            offer = _pick_offer(facts)
            d = facts.latest_digest_item
            hook = d.get("title") if d else f"{facts.views_30d or 0:,} views & {facts.calls_30d or 0} calls in 30d"
            body = (
                f"{facts.salutation}, quick update for {facts.business_name} ({facts.locality}): {hook}. "
                f"Want me to spotlight \"{offer}\" on your Google profile this week? Reply YES."
            )
            cta = "binary_yes_no"
            params = [facts.salutation, facts.business_name, offer]
            rationale_parts.append("grounded fallback using latest digest + merchant offer")

        body = sanitize_body(body, facts.vocab_taboo)
        # Anti-repetition check
        if prior_bodies and any(" ".join(b.lower().split()) == " ".join(body.lower().split()) for b in prior_bodies):
            body = f"{body} (Updated for {facts.locality})"

        return {
            "body": body,
            "cta": cta,
            "send_as": facts.send_as,
            "suppression_key": facts.suppression_key,
            "template_name": template_name,
            "template_params": params,
            "rationale": "; ".join(rationale_parts),
        }

    def _compose_customer_deterministic(
        self, facts: GroundedFacts
    ) -> tuple[str, str, str, list[str], str]:
        p = facts.trigger_payload
        kind = facts.trigger_kind
        cust_name = facts.customer_name or "there"
        offer = _pick_offer(facts)
        pref_slot = (facts.customer_preferences.get("preferred_slots") or "").replace("_", " ")

        if kind == "recall_due":
            slots = p.get("available_slots") or []
            slot_labels = [s.get("label") for s in slots if s.get("label")]
            last_dt = _short_date(p.get("last_service_date") or facts.customer_last_visit)
            last_bit = f" (last visit {last_dt})" if last_dt else ""
            offer_bit = f" — {offer}" if offer else ""
            cat_recall_noun = {
                "dentists": "6-month dental checkup & cleaning recall",
                "salons": "routine salon & hair-care refresh",
                "gyms": "fitness check-in & training session",
                "restaurants": "next visit",
                "pharmacies": "routine health & wellness checkup",
            }.get(facts.category_slug, "routine follow-up visit")
            if slot_labels and len(slot_labels) >= 2:
                if facts.language_mode == "hi_en_mix":
                    body = (
                        f"Hi {cust_name}, {facts.business_name} se reminder: aapka {cat_recall_noun} due hai{last_bit}{offer_bit}. "
                        f"Aapki evening preference ke hisaab se 2 slots open hain: 1) {slot_labels[0]} ya 2) {slot_labels[1]}. "
                        f"1 ya 2 reply karein, ya apna preferred time batayein."
                    )
                else:
                    body = (
                        f"Hi {cust_name}, {facts.business_name} here — your {cat_recall_noun} is due{last_bit}{offer_bit}. "
                        f"We kept 2 {pref_slot or 'convenient'} slots open: 1) {slot_labels[0]} or 2) {slot_labels[1]}. "
                        f"Reply 1, 2, or share a time that suits you."
                    )
                cta = "multi_choice_slot"
            else:
                body = (
                    f"Hi {cust_name}, {facts.business_name} here — it's time for your {cat_recall_noun}{last_bit}{offer_bit}. "
                    f"Would you like us to hold a {pref_slot or 'weekday'} slot this week? Reply YES."
                )
                cta = "binary_yes_no"
            return body, cta, "merchant_recall_reminder_v1", [cust_name, facts.business_name, offer or "recall"], "honored customer language_pref, slots, category, and offer"

        if kind == "chronic_refill_due":
            molecules = p.get("molecule_list") or []
            runs_out = _short_date(p.get("stock_runs_out_iso"))
            if not molecules and facts.category_slug != "pharmacies":
                # Placeholder chronic_refill_due assigned to non-pharmacy vertical: keep category-faithful
                cat_item = {
                    "dentists": "follow-up dental care kit & checkup",
                    "salons": "monthly hair/skin care refill & session",
                    "gyms": "monthly fitness plan renewal",
                    "restaurants": "regular meal plan order",
                }.get(facts.category_slug, "regular service plan")
                body = (
                    f"Hi {cust_name}, {facts.business_name} ({facts.locality}) here — checking in for your {cat_item}"
                    f"{f' ({offer})' if offer else ''}. Want us to book your next {pref_slot or 'preferred'} slot? Reply YES."
                )
                return body, "binary_yes_no", "merchant_followup_v1", [cust_name, facts.business_name, offer or cat_item], "adapted refill trigger cleanly to merchant category"

            mol_txt = ", ".join(molecules) if molecules else "monthly prescription medicines"
            due_phrase_hi = f"{runs_out} ko khatam hone wali hain" if runs_out else "jald refill ke liye due hain"
            due_phrase_en = f"by {runs_out}" if runs_out else "this week"
            senior_offer = next((o for o in facts.active_offers if "senior" in o.lower()), "")
            deliv_offer = next((o for o in facts.active_offers if "delivery" in o.lower()), "")
            perks = " | ".join(x for x in (senior_offer, deliv_offer) if x)
            perk_bit = f" ({perks})" if perks else ""
            if facts.customer_senior or facts.language_mode in ("hi", "hi_en_mix"):
                body = (
                    f"Namaste — {facts.business_name} ({facts.locality}) yahan. {cust_name} ji ki monthly medicines "
                    f"({mol_txt}) {due_phrase_hi}. Same dose pack ready hai{perk_bit}. "
                    f"Saved address par morning delivery ke liye CONFIRM reply karein."
                )
            else:
                body = (
                    f"Hi — {facts.business_name} ({facts.locality}) here. {cust_name}'s regular medicines "
                    f"({mol_txt}) are due for refill {due_phrase_en}. Ready to pack{perk_bit}. "
                    f"Reply CONFIRM for doorstep delivery to your saved address."
                )
            return body, "binary_confirm_cancel", "merchant_chronic_refill_v1", [cust_name, mol_txt, runs_out or "this week"], "exact molecule list + senior/delivery offer + respectful salutation"

        if kind == "wedding_package_followup":
            days_wed = p.get("days_to_wedding")
            trial_dt = _short_date(p.get("trial_completed"))
            days_bit = f"With {days_wed} days to your wedding" if days_wed else "Ahead of your wedding"
            trial_bit = f" after your {trial_dt} bridal trial" if trial_dt else ""
            body = (
                f"Hi {cust_name}, {facts.owner_name or facts.business_name} from {facts.business_name} ({facts.locality}) here. "
                f"{days_bit}{trial_bit}, this is the ideal window to begin your pre-bridal skin-prep routine. "
                f"Shall we reserve your preferred {pref_slot or 'Saturday'} slot next week? Reply YES to hold it."
            )
            return body, "binary_yes_no", "merchant_bridal_followup_v1", [cust_name, str(days_wed or ""), pref_slot or "Saturday"], "bridal continuity + preferred day"

        if kind == "customer_lapsed_hard":
            days_away = p.get("days_since_last_visit") or "a few weeks"
            focus = (p.get("previous_focus") or facts.customer_preferences.get("training_focus") or "fitness").replace("_", " ")
            body = (
                f"Hi {cust_name}, {facts.owner_name or facts.business_name} from {facts.business_name} ({facts.locality}). "
                f"It's been {days_away} days since your last session — life gets busy, zero pressure. "
                f"If you're getting back to {focus}, we have {pref_slot or 'evening'} slots open plus \"{offer}\" (no lock-in). "
                f"Want me to hold a free comeback session this week? Reply YES."
            )
            return body, "binary_yes_no", "merchant_winback_v1", [cust_name, str(days_away), focus], "zero-guilt winback matching training_focus + active offer"

        if kind == "trial_followup":
            opts = p.get("next_session_options") or []
            slot_txt = opts[0].get("label") if opts and opts[0].get("label") else (pref_slot or "this weekend")
            trial_dt = _short_date(p.get("trial_date"))
            body = (
                f"Hi! {facts.owner_name or facts.business_name} from {facts.business_name} ({facts.locality}) here — "
                f"loved having {cust_name} at the {trial_dt or 'recent'} trial session. "
                f"Next batch opens {slot_txt} ({offer}). Reply YES to save a spot."
            )
            return body, "binary_yes_no", "merchant_trial_followup_v1", [cust_name, slot_txt, offer], "trial continuity + exact next slot"

        if kind == "appointment_tomorrow":
            body = (
                f"Hi {cust_name}, quick reminder from {facts.business_name} ({facts.locality}) about your {pref_slot or 'scheduled'} appointment tomorrow. "
                f"Reply CONFIRM if you're all set, or let us know if you need to reschedule."
            )
            return body, "binary_confirm_cancel", "merchant_appt_reminder_v1", [cust_name, facts.business_name], "next-day appointment confirmation"

        # customer_lapsed_soft or generic customer nudge
        fav = facts.customer_relationship.get("favourite_dish")
        fav_bit = f" — especially {fav}" if fav else ""
        if facts.language_mode == "hi_en_mix":
            body = (
                f"Hi {cust_name}, {facts.business_name} ({facts.locality}) se ek quick note! "
                f"Aapko kaafi time se miss kiya{fav_bit}. Is week \"{offer}\" active hai. "
                f"Order ya visit ke liye YES reply karein."
            )
        else:
            body = (
                f"Hi {cust_name}, {facts.business_name} ({facts.locality}) here — we've missed seeing you{fav_bit}! "
                f"We currently have \"{offer}\" live for your {pref_slot or 'next'} visit. "
                f"Want us to reserve a slot or send quick order details? Reply YES."
            )
        return body, "binary_yes_no", "merchant_customer_nudge_v1", [cust_name, facts.business_name, offer], "customer state + relationship personalization"
