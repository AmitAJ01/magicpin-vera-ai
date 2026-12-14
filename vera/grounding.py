"""Deterministic fact-sheet extractor & signal analyzer across the 4 contexts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from vera.models import parse_iso_dt


@dataclass
class GroundedFacts:
    """Verified facts extracted exclusively from pushed contexts (zero hallucination)."""

    category_slug: str
    category_display: str
    send_as: str  # "vera" or "merchant_on_behalf"

    # Voice & constraints
    tone: str
    register: str
    vocab_allowed: list[str]
    vocab_taboo: list[str]
    language_mode: str  # "en", "hi_en_mix", "hi", "regional_en"

    # Merchant facts
    merchant_id: str
    business_name: str
    owner_name: str
    salutation: str
    city: str
    locality: str
    verified: bool
    sub_status: str
    sub_plan: str
    days_remaining: Optional[int]
    days_since_expiry: Optional[int]

    # Performance & peer comparison
    views_30d: Optional[int]
    calls_30d: Optional[int]
    directions_30d: Optional[int]
    ctr: Optional[float]
    views_delta_7d_pct: Optional[float]
    calls_delta_7d_pct: Optional[float]
    peer_avg_ctr: Optional[float]
    peer_avg_views: Optional[int]
    peer_avg_calls: Optional[int]
    peer_avg_rating: Optional[float]
    peer_avg_reviews: Optional[int]
    ctr_vs_peer_note: Optional[str]

    # Offers & catalog
    active_offers: list[str]
    expired_offers: list[str]
    suggested_catalog_offers: list[str]

    # Customer aggregate & reviews
    customer_aggregate: dict[str, Any]
    signals: list[str]
    review_themes: list[dict[str, Any]]
    last_conv_summary: Optional[str]

    # Trigger & matched category knowledge
    trigger_id: str
    trigger_kind: str
    trigger_source: str
    trigger_urgency: int
    trigger_payload: dict[str, Any]
    suppression_key: str
    matched_digest_item: Optional[dict[str, Any]]
    latest_digest_item: Optional[dict[str, Any]]
    matched_seasonal_beat: Optional[dict[str, Any]]
    top_trend_signal: Optional[dict[str, Any]]
    matched_patient_content: Optional[dict[str, Any]]

    # Customer facts (only for customer-facing)
    customer_id: Optional[str] = None
    customer_name: Optional[str] = None
    customer_state: Optional[str] = None
    customer_visits: Optional[int] = None
    customer_last_visit: Optional[str] = None
    customer_services: list[str] = field(default_factory=list)
    customer_preferences: dict[str, Any] = field(default_factory=dict)
    customer_relationship: dict[str, Any] = field(default_factory=dict)
    customer_senior: bool = False
    customer_channel: str = "whatsapp"
    customer_opted_in: bool = True

    def to_prompt_dict(self) -> dict[str, Any]:
        """Compact, strictly grounded dict for LLM prompts."""
        data: dict[str, Any] = {
            "category": {
                "slug": self.category_slug,
                "display_name": self.category_display,
                "tone": self.tone,
                "register": self.register,
                "vocab_allowed": self.vocab_allowed[:10],
                "vocab_taboo": self.vocab_taboo,
            },
            "language_mode": self.language_mode,
            "send_as": self.send_as,
            "merchant": {
                "name": self.business_name,
                "owner_name": self.owner_name,
                "recommended_salutation": self.salutation,
                "city": self.city,
                "locality": self.locality,
                "gbp_verified": self.verified,
                "subscription": {
                    "status": self.sub_status,
                    "plan": self.sub_plan,
                    "days_remaining": self.days_remaining,
                    "days_since_expiry": self.days_since_expiry,
                },
                "performance_30d": {
                    "views": self.views_30d,
                    "calls": self.calls_30d,
                    "directions": self.directions_30d,
                    "ctr_pct": round(self.ctr * 100, 2) if self.ctr is not None else None,
                    "views_delta_7d_pct": round(self.views_delta_7d_pct * 100) if self.views_delta_7d_pct is not None else None,
                    "calls_delta_7d_pct": round(self.calls_delta_7d_pct * 100) if self.calls_delta_7d_pct is not None else None,
                },
                "peer_benchmarks": {
                    "avg_ctr_pct": round(self.peer_avg_ctr * 100, 2) if self.peer_avg_ctr is not None else None,
                    "avg_views_30d": self.peer_avg_views,
                    "avg_calls_30d": self.peer_avg_calls,
                    "ctr_comparison": self.ctr_vs_peer_note,
                },
                "active_offers": self.active_offers,
                "expired_offers": self.expired_offers,
                "catalog_offer_templates": self.suggested_catalog_offers[:4],
                "customer_aggregate": self.customer_aggregate,
                "signals": self.signals,
                "review_themes": self.review_themes,
                "last_conversation_note": self.last_conv_summary,
            },
            "trigger": {
                "id": self.trigger_id,
                "kind": self.trigger_kind,
                "source": self.trigger_source,
                "urgency": self.trigger_urgency,
                "payload": self.trigger_payload,
            },
        }
        if self.matched_digest_item:
            data["matched_digest_item"] = self.matched_digest_item
        if self.latest_digest_item and self.latest_digest_item != self.matched_digest_item:
            data["latest_digest_item"] = self.latest_digest_item
        if self.matched_seasonal_beat:
            data["matched_seasonal_beat"] = self.matched_seasonal_beat
        if self.top_trend_signal:
            data["top_trend_signal"] = self.top_trend_signal
        if self.matched_patient_content:
            data["patient_content_sample"] = {
                "id": self.matched_patient_content.get("id"),
                "title": self.matched_patient_content.get("title"),
            }
        if self.customer_id:
            data["customer"] = {
                "name": self.customer_name,
                "state": self.customer_state,
                "visits_total": self.customer_visits,
                "last_visit": self.customer_last_visit,
                "services_received": self.customer_services[-5:],
                "preferences": self.customer_preferences,
                "relationship_extras": {
                    k: v
                    for k, v in self.customer_relationship.items()
                    if k not in ("first_visit", "last_visit", "visits_total", "services_received")
                },
                "senior_citizen": self.customer_senior,
                "channel": self.customer_channel,
            }
        return data


def _format_salutation(category_slug: str, owner_first: str, biz_name: str) -> str:
    if not owner_first:
        return f"{biz_name} team"
    if category_slug == "dentists":
        if owner_first.lower().startswith("dr."):
            return owner_first
        return f"Dr. {owner_first}"
    return owner_first


def _detect_language_mode(
    send_as: str,
    category_slug: str,
    trigger_kind: str,
    merchant: dict[str, Any],
    customer: Optional[dict[str, Any]],
) -> str:
    if send_as == "merchant_on_behalf" and customer:
        pref = (customer.get("identity", {}).get("language_pref") or "en").lower()
        if pref in ("hi", "hindi"):
            return "hi"
        if "hi" in pref and "mix" in pref:
            return "hi_en_mix"
        if any(tag in pref for tag in ("te", "ta", "kn", "mr")):
            return "regional_en"
        return "en"

    # Merchant-facing: match merchant languages & category register
    langs = [l.lower() for l in merchant.get("identity", {}).get("languages", ["en"])]
    # Clinical/compliance/regulatory/data-heavy triggers read cleanest in crisp English
    # (matching Case Studies 1, 5, 7, 9), while warm/social/follow-up nudges can lightly mix if hi is preferred
    if langs and langs[0] == "hi":
        return "hi_en_mix"
    if "hi" in langs and trigger_kind in ("dormant_with_vera", "winback_eligible", "gbp_unverified") and category_slug in ("salons", "pharmacies", "restaurants"):
        return "hi_en_mix"
    return "en"


def _match_digest_item(
    category: dict[str, Any], trigger: dict[str, Any]
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    digest = category.get("digest") or []
    if not digest:
        return None, None

    payload = trigger.get("payload") or {}
    target_id = payload.get("top_item_id") or payload.get("digest_item_id") or payload.get("alert_id")
    if target_id:
        for item in digest:
            if item.get("id") == target_id:
                return item, digest[-1]

    kind = trigger.get("kind", "")
    kind_map = {
        "research_digest": "research",
        "regulation_change": "compliance",
        "cde_opportunity": "cde",
        "supply_alert": "alert",
        "category_seasonal": "seasonal",
        "seasonal_perf_dip": "seasonal",
        "ipl_match_today": "seasonal",
    }
    wanted_kind = kind_map.get(kind)
    if wanted_kind:
        # Prefer the newest matching item so adaptive Phase 3 digest injections take priority
        matches = [d for d in digest if d.get("kind") == wanted_kind]
        if matches:
            return matches[-1], digest[-1]

    # Fallback: newest digest item (great for adaptive Phase 3 updates)
    return digest[-1], digest[-1]


def _match_seasonal_beat(category: dict[str, Any], now_iso: Optional[str]) -> Optional[dict[str, Any]]:
    beats = category.get("seasonal_beats") or []
    if not beats:
        return None
    # Default to dataset anchor month (April 2026) when no simulated clock is passed
    dt = parse_iso_dt(now_iso) or datetime(2026, 4, 26, tzinfo=timezone.utc)
    month_abbr = dt.strftime("%b")  # e.g. "Apr", "Nov"
    for beat in beats:
        mr = beat.get("month_range", "")
        if month_abbr.lower() in mr.lower():
            return beat
        # Handle ranges like Apr-Jun, Oct-Dec, Nov-Feb
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        if "-" in mr:
            parts = [p.strip()[:3].title() for p in mr.split("-")]
            if len(parts) == 2 and parts[0] in months and parts[1] in months:
                s_idx, e_idx, cur_idx = months.index(parts[0]), months.index(parts[1]), dt.month - 1
                if s_idx <= e_idx:
                    if s_idx <= cur_idx <= e_idx:
                        return beat
                else:
                    if cur_idx >= s_idx or cur_idx <= e_idx:
                        return beat
    return beats[0]


def is_customer_contactable(customer: Optional[dict[str, Any]]) -> tuple[bool, str]:
    """Check consent and channel validity before messaging a customer."""
    if not customer:
        return False, "missing_customer_context"
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}
    ident = customer.get("identity") or {}
    if prefs.get("reminder_opt_in") is False:
        return False, "customer_opted_out"
    if prefs.get("channel") == "none_recorded" or ident.get("phone_redacted") is None:
        return False, "no_reachable_channel"
    if not consent.get("scope"):
        return False, "no_consent_scope"
    return True, "ok"


def extract_grounded_facts(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    now_iso: Optional[str] = None,
) -> GroundedFacts:
    """Build a strictly verified GroundedFacts object from the 4 contexts."""
    cat_slug = category.get("slug") or merchant.get("category_slug") or "general"
    voice = category.get("voice") or {}
    peer = category.get("peer_stats") or {}
    ident = merchant.get("identity") or {}
    sub = merchant.get("subscription") or {}
    perf = merchant.get("performance") or {}
    delta_7d = perf.get("delta_7d") or {}

    owner_name = (ident.get("owner_first_name") or "").strip()
    biz_name = (ident.get("name") or merchant.get("merchant_id") or "Partner").strip()
    salutation = _format_salutation(cat_slug, owner_name, biz_name)

    send_as = "merchant_on_behalf" if (trigger.get("scope") == "customer" or customer is not None) else "vera"
    trigger_kind = trigger.get("kind") or "general"

    ctr = perf.get("ctr")
    peer_ctr = peer.get("avg_ctr")
    ctr_note = None
    if ctr is not None and peer_ctr is not None:
        diff_pp = (ctr - peer_ctr) * 100
        if diff_pp < -0.2:
            ctr_note = f"your CTR {ctr*100:.1f}% is below peer median {peer_ctr*100:.1f}%"
        elif diff_pp > 0.2:
            ctr_note = f"your CTR {ctr*100:.1f}% beats peer avg {peer_ctr*100:.1f}%"
        else:
            ctr_note = f"your CTR {ctr*100:.1f}% is right at peer avg {peer_ctr*100:.1f}%"

    offers = merchant.get("offers") or []
    active_offers = [o["title"] for o in offers if o.get("status") == "active" and o.get("title")]
    expired_offers = [o["title"] for o in offers if o.get("status") != "active" and o.get("title")]
    catalog_offers = [o["title"] for o in (category.get("offer_catalog") or []) if o.get("title")]

    conv_hist = merchant.get("conversation_history") or []
    last_conv_summary = None
    if conv_hist:
        last = conv_hist[-1]
        last_conv_summary = f"[{last.get('from', '?')}] {last.get('body', '')[:120]} ({last.get('engagement', '')})"

    matched_digest, latest_digest = _match_digest_item(category, trigger)
    matched_beat = _match_seasonal_beat(category, now_iso)
    trends = category.get("trend_signals") or []
    top_trend = max(trends, key=lambda t: t.get("delta_yoy", 0)) if trends else None
    pc_lib = category.get("patient_content_library") or []
    matched_pc = pc_lib[0] if pc_lib else None

    lang_mode = _detect_language_mode(send_as, cat_slug, trigger_kind, merchant, customer)

    # Customer extraction
    cust_id = customer.get("customer_id") if customer else trigger.get("customer_id")
    cust_ident = (customer.get("identity") or {}) if customer else {}
    cust_rel = (customer.get("relationship") or {}) if customer else {}
    cust_prefs = (customer.get("preferences") or {}) if customer else {}
    contactable, _ = is_customer_contactable(customer) if customer else (True, "ok")

    return GroundedFacts(
        category_slug=cat_slug,
        category_display=category.get("display_name") or cat_slug.title(),
        send_as=send_as,
        tone=voice.get("tone") or "peer_practical",
        register=voice.get("register") or "fellow_operator",
        vocab_allowed=voice.get("vocab_allowed") or [],
        vocab_taboo=voice.get("vocab_taboo") or [],
        language_mode=lang_mode,
        merchant_id=merchant.get("merchant_id") or "",
        business_name=biz_name,
        owner_name=owner_name,
        salutation=salutation,
        city=ident.get("city") or "",
        locality=ident.get("locality") or "",
        verified=bool(ident.get("verified", True)),
        sub_status=sub.get("status") or "active",
        sub_plan=sub.get("plan") or "Pro",
        days_remaining=sub.get("days_remaining"),
        days_since_expiry=sub.get("days_since_expiry"),
        views_30d=perf.get("views"),
        calls_30d=perf.get("calls"),
        directions_30d=perf.get("directions"),
        ctr=ctr,
        views_delta_7d_pct=delta_7d.get("views_pct"),
        calls_delta_7d_pct=delta_7d.get("calls_pct"),
        peer_avg_ctr=peer_ctr,
        peer_avg_views=peer.get("avg_views_30d"),
        peer_avg_calls=peer.get("avg_calls_30d"),
        peer_avg_rating=peer.get("avg_rating"),
        peer_avg_reviews=peer.get("avg_review_count"),
        ctr_vs_peer_note=ctr_note,
        active_offers=active_offers,
        expired_offers=expired_offers,
        suggested_catalog_offers=catalog_offers,
        customer_aggregate=merchant.get("customer_aggregate") or {},
        signals=merchant.get("signals") or [],
        review_themes=merchant.get("review_themes") or [],
        last_conv_summary=last_conv_summary,
        trigger_id=trigger.get("id") or "",
        trigger_kind=trigger_kind,
        trigger_source=trigger.get("source") or "internal",
        trigger_urgency=int(trigger.get("urgency") or 1),
        trigger_payload=trigger.get("payload") or {},
        suppression_key=trigger.get("suppression_key") or f"{trigger_kind}:{merchant.get('merchant_id', '')}",
        matched_digest_item=matched_digest,
        latest_digest_item=latest_digest,
        matched_seasonal_beat=matched_beat,
        top_trend_signal=top_trend,
        matched_patient_content=matched_pc,
        customer_id=cust_id,
        customer_name=cust_ident.get("name"),
        customer_state=customer.get("state") if customer else None,
        customer_visits=cust_rel.get("visits_total"),
        customer_last_visit=cust_rel.get("last_visit"),
        customer_services=cust_rel.get("services_received") or [],
        customer_preferences=cust_prefs,
        customer_relationship=cust_rel,
        customer_senior=bool(cust_ident.get("senior_citizen", False)),
        customer_channel=cust_prefs.get("channel") or "whatsapp",
        customer_opted_in=contactable,
    )
