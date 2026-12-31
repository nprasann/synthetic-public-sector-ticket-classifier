"""A fixed phrase baseline with an explicit manual-review outcome."""

from __future__ import annotations

import re
from dataclasses import dataclass

MANUAL_REVIEW = "manual_review"
RULES_VERSION = "phrase-baseline-v1"
# These initial phrases are hypotheses, not rules tuned to maximize test scores.
PHRASES: dict[str, tuple[str, ...]] = {
    "policy_question": ("what is the policy", "which policy", "does the policy", "policy guidance", "what are the rules"),
    "login_issue": ("sign in", "log in", "login", "locked out", "password reset", "multifactor", "authentication"),
    "incident_report": ("stopped working", "outage", "not printing", "shuts down", "unavailable", "frozen"),
    "training_request": ("enroll", "register", "training session", "training materials", "refresher", "workshop"),
    "data_privacy": ("privacy", "personal information", "redact", "wrong recipient", "confidential", "mask identifiers"),
    "document_access": ("permission denied", "read access", "contributor access", "access request", "cannot open", "can't open"),
}


@dataclass(frozen=True)
class RulePrediction:
    label: str
    matched_labels: tuple[str, ...]
    reason: str


def classify_rules(text: str) -> RulePrediction:
    """Abstain on zero or multiple category matches instead of hiding conflicts."""
    normalized = " ".join(text.casefold().split())
    matches = tuple(
        label for label, phrases in PHRASES.items()
        if any(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", normalized) for phrase in phrases)
    )
    if len(matches) == 1:
        return RulePrediction(matches[0], matches, "one_category_matched")
    reason = "conflicting_categories" if matches else "no_phrase_matched"
    return RulePrediction(MANUAL_REVIEW, matches, reason)
