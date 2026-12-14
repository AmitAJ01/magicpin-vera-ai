"""Post-composition validation and compliance guardrails."""

from __future__ import annotations

import re
from typing import Iterable

VALID_CTAS = {
    "open_ended",
    "binary_yes_no",
    "binary_confirm_cancel",
    "multi_choice_slot",
    "none",
}

PREAMBLE_PATTERNS = [
    r"^\s*i hope you(?:'re| are) doing well[.,!\s-]*",
    r"^\s*hope this message finds you well[.,!\s-]*",
    r"^\s*i(?:'m| am) reaching out today to\s*",
]

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def sanitize_body(body: str, vocab_taboo: Iterable[str] = ()) -> str:
    """Enforce WhatsApp compliance: no raw URLs, no generic preambles, no taboo phrases."""
    text = (body or "").strip()

    # Remove raw URLs (Example F.4: Meta rejects URLs, -3 penalty)
    text = URL_PATTERN.sub("", text)

    # Remove fluffy preambles
    for pat in PREAMBLE_PATTERNS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)

    # Neutralize category taboo words/phrases
    for taboo in vocab_taboo:
        clean_taboo = taboo.split("(")[0].strip()
        if not clean_taboo or len(clean_taboo) < 4:
            continue
        pattern = re.compile(re.escape(clean_taboo), re.IGNORECASE)
        if pattern.search(text):
            text = pattern.sub("", text)

    # Clean up extra whitespace from removals while preserving intentional newlines
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = "\n".join(lines).strip()
    text = re.sub(r"\s+([,.;!?])", r"\1", text)
    return text


def normalize_cta(cta: str | None) -> str:
    val = (cta or "open_ended").strip().lower()
    if val in VALID_CTAS:
        return val
    if "binary" in val or "yes" in val:
        return "binary_yes_no"
    if "confirm" in val:
        return "binary_confirm_cancel"
    if "slot" in val or "choice" in val:
        return "multi_choice_slot"
    if "none" in val:
        return "none"
    return "open_ended"


def validate_composed_output(
    body: str,
    vocab_taboo: Iterable[str] = (),
    prior_bodies: Iterable[str] = (),
) -> tuple[bool, list[str]]:
    """Return (is_valid, list_of_issues) for a candidate message."""
    issues: list[str] = []
    if not body or not body.strip():
        issues.append("empty_body")
        return False, issues
    if URL_PATTERN.search(body):
        issues.append("contains_raw_url")
    lower = body.lower()
    for taboo in vocab_taboo:
        clean_taboo = taboo.split("(")[0].strip().lower()
        if clean_taboo and len(clean_taboo) >= 4 and clean_taboo in lower:
            issues.append(f"taboo_phrase:{clean_taboo}")
    norm = " ".join(lower.split())
    for prev in prior_bodies:
        if " ".join(prev.lower().split()) == norm:
            issues.append("duplicate_body")
            break
    return len(issues) == 0, issues
