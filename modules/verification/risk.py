"""Explainable review-priority score from verification checks."""

from __future__ import annotations

from config.risk_rules import RISK_RULES, RISK_THRESHOLDS
from schemas.common import CheckStatus, FindingSeverity
from schemas.verification import RiskAssessment, RiskContribution, VerificationCheck

FINDING_STATUSES = {CheckStatus.MISMATCH, CheckStatus.MISSING, CheckStatus.UNREADABLE, CheckStatus.NEEDS_REVIEW}


def assess_risk(checks: list[VerificationCheck]) -> RiskAssessment:
    """One contribution per rule, however many checks triggered it, so repeats cannot
    inflate the score. Rules missing from config/risk_rules.py contribute nothing."""
    triggered: dict[str, list[VerificationCheck]] = {}
    for check in checks:
        if check.status in FINDING_STATUSES and check.rule_id in RISK_RULES:
            triggered.setdefault(check.rule_id, []).append(check)
    contributions = [RiskContribution(
        rule_id=rule, points=RISK_RULES[rule]["points"], severity=FindingSeverity(RISK_RULES[rule]["severity"]),
        reason=" ".join(dict.fromkeys(c.description for c in found)),
        related_check="; ".join(dict.fromkeys(c.check_name for c in found)),
    ) for rule, found in triggered.items()]
    contributions.sort(key=lambda c: (-c.points, c.rule_id))
    total = sum(c.points for c in contributions)
    score = min(100, total)
    category = next(name for name, (low, high) in RISK_THRESHOLDS.items() if low <= score <= high)
    if contributions:
        parts = ", ".join(f"{c.rule_id} (+{c.points})" for c in contributions)
        explanation = f"Review priority {score}/100: {parts}." + (" Capped at 100." if total > 100 else "")
    else:
        explanation = "No configured rule was triggered. This does not establish that the document is authentic."
    return RiskAssessment(score=score, category=category, contributions=contributions,
                          explanation=explanation + " The score ranks documents for review; it is not a fraud probability.")
