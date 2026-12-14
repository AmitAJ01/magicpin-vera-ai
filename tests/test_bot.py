"""Comprehensive test suite for Vera challenge bot endpoints, grounding, restraint, and replays."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bot  # noqa: E402
from conversation_handlers import respond  # noqa: E402
from vera.models import ConversationState, ConversationTurn  # noqa: E402
from vera.validator import URL_PATTERN  # noqa: E402

EXPANDED_DIR = ROOT / "dataset" / "expanded"


@pytest.fixture(autouse=True)
def reset_bot_state():
    bot.store.reset()
    yield
    bot.store.reset()


@pytest.fixture
def client() -> TestClient:
    return TestClient(bot.app)


def _load_expanded():
    cats = {
        json.loads(p.read_text(encoding="utf-8"))["slug"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (EXPANDED_DIR / "categories").glob("*.json")
    }
    merchants = {
        json.loads(p.read_text(encoding="utf-8"))["merchant_id"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (EXPANDED_DIR / "merchants").glob("*.json")
    }
    customers = {
        json.loads(p.read_text(encoding="utf-8"))["customer_id"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (EXPANDED_DIR / "customers").glob("*.json")
    }
    triggers = {
        json.loads(p.read_text(encoding="utf-8"))["id"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (EXPANDED_DIR / "triggers").glob("*.json")
    }
    return cats, merchants, customers, triggers


def test_healthz_and_metadata(client: TestClient):
    r1 = client.get("/v1/healthz")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "ok"
    assert d1["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}

    r2 = client.get("/v1/metadata")
    assert r2.status_code == 200
    d2 = r2.json()
    for key in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
        assert key in d2


def test_context_idempotency_and_versioning(client: TestClient):
    cats, merchants, _, _ = _load_expanded()
    dentists = cats["dentists"]

    # Invalid scope -> 400
    bad = client.post(
        "/v1/context",
        json={"scope": "unknown", "context_id": "x", "version": 1, "payload": {}, "delivered_at": "2026-04-26T10:00:00Z"},
    )
    assert bad.status_code == 400
    assert bad.json()["reason"] == "invalid_scope"

    # Initial v1 -> 200
    ok1 = client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists, "delivered_at": "2026-04-26T10:00:00Z"},
    )
    assert ok1.status_code == 200
    assert ok1.json()["accepted"] is True

    # Duplicate v1 -> 409 stale_version
    dup = client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": dentists, "delivered_at": "2026-04-26T10:00:00Z"},
    )
    assert dup.status_code == 409
    assert dup.json()["accepted"] is False
    assert dup.json()["reason"] == "stale_version"
    assert dup.json()["current_version"] == 1

    # Higher v2 -> 200
    ok2 = client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 2, "payload": dentists, "delivered_at": "2026-04-26T10:05:00Z"},
    )
    assert ok2.status_code == 200
    assert ok2.json()["accepted"] is True

    # Push a merchant and verify healthz counts
    m001 = merchants["m_001_drmeera_dentist_delhi"]
    client.post(
        "/v1/context",
        json={"scope": "merchant", "context_id": m001["merchant_id"], "version": 1, "payload": m001, "delivered_at": "2026-04-26T10:05:00Z"},
    )
    hz = client.get("/v1/healthz").json()
    assert hz["contexts_loaded"] == {"category": 1, "merchant": 1, "customer": 0, "trigger": 0}


def test_warmup_255_contexts_and_teardown(client: TestClient):
    cats, merchants, customers, _ = _load_expanded()
    for slug, c in cats.items():
        assert client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": c}).status_code == 200
    for mid, m in merchants.items():
        assert client.post("/v1/context", json={"scope": "merchant", "context_id": mid, "version": 1, "payload": m}).status_code == 200
    for cid, cu in customers.items():
        assert client.post("/v1/context", json={"scope": "customer", "context_id": cid, "version": 1, "payload": cu}).status_code == 200

    hz = client.get("/v1/healthz").json()
    assert hz["contexts_loaded"] == {"category": 5, "merchant": 50, "customer": 200, "trigger": 0}

    td = client.post("/v1/teardown")
    assert td.status_code == 200
    assert client.get("/v1/healthz").json()["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}


def test_tick_adaptive_injection_and_suppression(client: TestClient):
    cats, merchants, customers, triggers = _load_expanded()
    for slug, c in cats.items():
        client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": c})
    for mid, m in merchants.items():
        client.post("/v1/context", json={"scope": "merchant", "context_id": mid, "version": 1, "payload": m})
    for cid, cu in customers.items():
        client.post("/v1/context", json={"scope": "customer", "context_id": cid, "version": 1, "payload": cu})

    # Adaptive v2 injection of a new compliance item in dentists
    dentists_v2 = json.loads(json.dumps(cats["dentists"]))
    dentists_v2["digest"].append({
        "id": "d_2026W18_new_laser_guideline",
        "kind": "research",
        "title": "Diode laser gingival contouring cuts bleeding time by 64%",
        "source": "JIDA Nov 2026, p.22",
        "trial_n": 840,
        "summary": "64% lower chairside bleeding vs scalpel in 840-patient multi-center study.",
    })
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 2, "payload": dentists_v2})

    # Trigger pointing to placeholder research_digest for Dr. Meera
    new_trg = {
        "id": "trg_adaptive_test",
        "scope": "merchant",
        "kind": "research_digest",
        "source": "external",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "customer_id": None,
        "payload": {"placeholder": True},
        "urgency": 3,
        "suppression_key": "adaptive:test:w18",
    }
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_adaptive_test", "version": 1, "payload": new_trg})

    t_resp = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_adaptive_test"]})
    assert t_resp.status_code == 200
    actions = t_resp.json()["actions"]
    assert len(actions) == 1
    assert "JIDA Nov 2026" in actions[0]["body"]
    assert "64%" in actions[0]["body"]
    assert not URL_PATTERN.search(actions[0]["body"])

    # Calling tick again with same trigger must suppress duplicate send
    t_resp2 = client.post("/v1/tick", json={"now": "2026-04-26T10:40:00Z", "available_triggers": ["trg_adaptive_test"]})
    assert t_resp2.json()["actions"] == []


def test_opted_out_customer_restraint(client: TestClient):
    cats, merchants, customers, _ = _load_expanded()
    client.post("/v1/context", json={"scope": "category", "context_id": "pharmacies", "version": 1, "payload": cats["pharmacies"]})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_010_sunrisepharm_pharmacy_lucknow", "version": 1, "payload": merchants["m_010_sunrisepharm_pharmacy_lucknow"]})
    client.post("/v1/context", json={"scope": "customer", "context_id": "c_015_anonymous_for_m010", "version": 1, "payload": customers["c_015_anonymous_for_m010"]})

    trg = {
        "id": "trg_optout_cust",
        "scope": "customer",
        "kind": "recall_due",
        "source": "internal",
        "merchant_id": "m_010_sunrisepharm_pharmacy_lucknow",
        "customer_id": "c_015_anonymous_for_m010",
        "payload": {},
        "urgency": 3,
        "suppression_key": "recall:c_015",
    }
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_optout_cust", "version": 1, "payload": trg})
    res = client.post("/v1/tick", json={"now": "2026-04-26T11:00:00Z", "available_triggers": ["trg_optout_cust"]})
    assert res.json()["actions"] == []


def test_replay_auto_reply_hell_same_and_cross_conv(client: TestClient):
    auto_msg = "Thank you for contacting us! Our team will respond shortly."
    # Cross-conversation pattern used by judge_simulator.py
    actions = []
    for i in range(1, 5):
        r = client.post(
            "/v1/reply",
            json={
                "conversation_id": f"conv_auto_{i}",
                "merchant_id": "m_001_drmeera_dentist_delhi",
                "from_role": "merchant",
                "message": auto_msg,
                "received_at": f"2026-04-26T10:0{i}:00Z",
                "turn_number": i + 1,
            },
        )
        assert r.status_code == 200
        actions.append(r.json()["action"])
        if r.json()["action"] == "end":
            break
    assert actions == ["send", "wait", "end"]


def test_replay_intent_transition_and_hostile_and_curveball(client: TestClient):
    cats, merchants, _, _ = _load_expanded()
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cats["dentists"]})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1, "payload": merchants["m_001_drmeera_dentist_delhi"]})

    # Intent transition
    r_intent = client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_intent_1",
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Ok lets do it. Whats next?",
            "received_at": "2026-04-26T10:15:00Z",
            "turn_number": 2,
        },
    ).json()
    assert r_intent["action"] == "send"
    lower = r_intent["body"].lower()
    assert any(w in lower for w in ("done", "sending", "draft", "here", "confirm", "proceed", "next"))
    assert not any(w in lower for w in ("would you", "do you", "can you tell", "what if", "how about"))

    # Curveball GST question
    r_curve = client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_curve_1",
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Btw can you also help me file my GST this month?",
            "received_at": "2026-04-26T10:20:00Z",
            "turn_number": 2,
        },
    ).json()
    assert r_curve["action"] == "send"
    assert "ca" in r_curve["body"].lower() or "outside" in r_curve["body"].lower()

    # Hostile opt-out + subsequent tick suppression
    r_hostile = client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_hostile_1",
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Stop messaging me. This is useless spam.",
            "received_at": "2026-04-26T10:25:00Z",
            "turn_number": 2,
        },
    ).json()
    assert r_hostile["action"] == "end"

    trg = {
        "id": "trg_after_hostile",
        "scope": "merchant",
        "kind": "curious_ask_due",
        "source": "internal",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "customer_id": None,
        "payload": {},
        "urgency": 2,
        "suppression_key": "curious:after_hostile",
    }
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_after_hostile", "version": 1, "payload": trg})
    tick_after = client.post("/v1/tick", json={"now": "2026-04-26T10:30:00Z", "available_triggers": ["trg_after_hostile"]}).json()
    assert tick_after["actions"] == []


def test_standalone_conversation_handler():
    state = ConversationState(
        conversation_id="conv_standalone_1",
        merchant_id="m_001_drmeera_dentist_delhi",
        turns=[ConversationTurn(ts="2026-04-26T10:00:00Z", from_role="vera", body="Dr. Meera, JIDA abstract ready.")],
    )
    out = respond(state, "Yes send it now")
    assert out["action"] == "send"
    assert "confirm" in out["body"].lower() or "sending" in out["body"].lower() or "draft" in out["body"].lower()


def test_all_30_canonical_submission_pairs_valid():
    cats, merchants, customers, triggers = _load_expanded()
    pairs = json.loads((EXPANDED_DIR / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]
    assert len(pairs) == 30

    for pair in pairs:
        trg = triggers[pair["trigger_id"]]
        m = merchants[pair["merchant_id"]]
        cat = cats[m["category_slug"]]
        cust = customers.get(pair["customer_id"]) if pair.get("customer_id") else None

        res = bot.compose(category=cat, merchant=m, trigger=trg, customer=cust)
        assert res["body"]
        assert not URL_PATTERN.search(res["body"])
        assert res["send_as"] in ("vera", "merchant_on_behalf")
        assert res["rationale"]
        for taboo in cat.get("voice", {}).get("vocab_taboo", []):
            clean_taboo = taboo.split("(")[0].strip().lower()
            if len(clean_taboo) >= 4:
                assert clean_taboo not in res["body"].lower()
