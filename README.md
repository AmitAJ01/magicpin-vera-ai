# Vera Merchant AI Assistant — Challenge Submission

## Approach

We built a **hybrid 4-context composition and conversation engine** ([bot.py](file:///e:/ALL%20PROJECTS/magicpin/bot.py)) designed for zero-hallucination specificity, strict category/language fit, and fast deterministic response times (`<30s` SLA, sub-second in deterministic mode).

### Architecture
1. **Stateful Versioned Context Store ([vera/store.py](file:///e:/ALL%20PROJECTS/magicpin/vera/store.py))**:
   - Thread-safe storage for `category`, `merchant`, `customer`, and `trigger` contexts keyed by `(scope, context_id)` with idempotent version enforcement (`200` on higher version, `409 stale_version` on same/older version, `400` on invalid scope).
   - Tracks `suppression_key` / `trigger_id` deduplication, per-merchant cooldowns (`wait` backoff and 30-day hostile opt-out), and anti-repetition history per conversation.
2. **Deterministic Grounding Layer ([vera/grounding.py](file:///e:/ALL%20PROJECTS/magicpin/vera/grounding.py))**:
   - Extracts strictly verified facts across the 4 pushed contexts: owner salutation (`Dr.` prefix for dentists), peer CTR/views/calls comparisons, active/expired catalog offers, matched `digest` research/compliance items (preferring latest pushed versions for Phase 3 adaptive updates), `seasonal_beats`, `trend_signals`, and customer preferences/consent.
   - Enforces customer contactability restraint (skips triggers for opted-out or unreachable customers like `reminder_opt_in: false`).
3. **Trigger-Routed Hybrid Composer ([vera/composer.py](file:///e:/ALL%20PROJECTS/magicpin/vera/composer.py))**:
   - Routes by `trigger.kind` and `send_as` (`vera` vs `merchant_on_behalf`) across all 24+ trigger types and 5 verticals (`dentists`, `salons`, `restaurants`, `gyms`, `pharmacies`).
   - Supports any LLM provider at `temperature=0` via [vera/llm_client.py](file:///e:/ALL%20PROJECTS/magicpin/vera/llm_client.py), backed by a grounded deterministic composer so the bot works reliably with or without external API keys.
   - Applies domain judgment (e.g., contrarian Saturday IPL `-12%` dine-in insight pushing delivery/BOGO instead of dine-in promos; reframing April–June gym lulls to retention; pivoting distant festival triggers to active seasonal windows).
4. **Compliance Validator ([vera/validator.py](file:///e:/ALL%20PROJECTS/magicpin/vera/validator.py))**:
   - Strips raw URLs (preventing Meta `-3` rejection penalties), removes `vocab_taboo` phrases and generic preambles, normalizes single CTAs, and guards against verbatim repetition.
5. **Multi-Turn Reply State Machine ([vera/reply_handler.py](file:///e:/ALL%20PROJECTS/magicpin/vera/reply_handler.py) & [conversation_handlers.py](file:///e:/ALL%20PROJECTS/magicpin/conversation_handlers.py))**:
   - **Auto-reply detection**: Detects canned WA Business auto-replies (EN/Hinglish) and verbatim repeats both within a conversation and across recent turns for the same merchant (flag once → `wait` → `end`).
   - **Intent transition**: Immediately switches to ACTION mode upon commitment (`"ok let's do it"`, `"yes"`, `"mujhe judna hai"`) with concrete drafts/confirmations and zero qualifying questions.
   - **Hostile/opt-out & curveballs**: Gracefully `end`s + suppresses for 30 days on hostility/opt-out; politely declines off-topic asks (e.g., GST filing) and redirects to the active thread.

## Tradeoffs Made
- **In-memory state vs external DB**: Chosen for zero-latency warmup and single-process deployment simplicity (easily swappable for Redis/SQLite if horizontal scaling is needed).
- **LLM + deterministic fallback**: Guarantees zero timeouts and zero hallucinations even under API rate limits or unconfigured keys, at the cost of slightly more structured copy when running purely deterministically.
- **Strict no-URL sanitizer**: Strips all raw URLs from `body` to satisfy Meta template rules in `api-call-examples.md` (`Example F.4`).

## What Additional Context Would Help Most
1. **Per-merchant historical open/reply rate by `trigger.kind` and time-of-day** to optimize send timing and trigger suppression thresholds.
2. **Real-time calendar slot availability** (beyond static trigger payloads) for booking-heavy categories (`dentists`, `salons`).
3. **Merchant-specific preferred tone/Hinglish slider** learned from prior replies rather than static language tags.

## Running & Deploying

### Local
```bash
pip install -r requirements.txt
# Optional: copy .env.example to .env and set your team info / LLM API key
python bot.py
```

Run tests and regenerate `submission.jsonl`:
```bash
pytest -v tests/test_bot.py
python dataset/generate_dataset.py --seed-dir dataset --out dataset/expanded
python scripts/generate_submission.py
```

### Deploy on Render (via GitHub Blueprint)
1. Push this repository to GitHub (`.env` is gitignored via `.gitignore`).
2. In Render, click **New + → Blueprint** (or **Web Service**) and connect your GitHub repo.
3. Render reads [render.yaml](render.yaml) and [Dockerfile](Dockerfile) automatically (`/v1/healthz` health check, dynamic `$PORT`).
4. Set `TEAM_NAME`, `TEAM_MEMBERS`, `CONTACT_EMAIL`, and optionally `LLM_PROVIDER` (`gemini`) + `LLM_API_KEY` in Render's Environment settings.
5. Submit the resulting `https://<service>.onrender.com` base URL in the Vera Challenge portal.
