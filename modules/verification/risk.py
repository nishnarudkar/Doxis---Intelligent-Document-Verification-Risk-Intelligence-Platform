
"""Explainable review-priority scoring from document verification checks.

This module converts verification findings into a bounded review-priority
score. It does not calculate the probability of fraud or authenticate a
document.

Scoring principles:
    1. Only finding statuses contribute to the score.
    2. Each configured rule contributes at most once.
    3. Repeated findings are retained as supporting evidence.
    4. Configured rule weights determine contribution points.
    5. Final score is capped at 100.
    6. Every contribution is explainable.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from config.risk_rules import RISK_RULES, RISK_THRESHOLDS
from schemas.common import CheckStatus, FindingSeverity
from schemas.verification import (
    RiskAssessment,
    RiskContribution,
    VerificationCheck,
)


# Only these statuses represent findings that can increase review priority.
FINDING_STATUSES = {
    CheckStatus.MISMATCH,
    CheckStatus.MISSING,
    CheckStatus.UNREADABLE,
    CheckStatus.NEEDS_REVIEW,
}

MAX_RISK_SCORE = 100


# ---------------------------------------------------------------------
# 1. Validate and read rule configuration
# ---------------------------------------------------------------------

def _get_rule_config(rule_id: str) -> dict[str, Any] | None:
    """Return a valid configuration for a known risk rule."""

    config = RISK_RULES.get(rule_id)

    if config is None:
        return None

    if not isinstance(config, dict):
        raise ValueError(
            f"Risk rule '{rule_id}' must have a dictionary configuration."
        )

    points = config.get("points")
    severity = config.get("severity")

    if (
        not isinstance(points, int)
        or isinstance(points, bool)
        or points < 0
    ):
        raise ValueError(
            f"Risk rule '{rule_id}' must have non-negative integer points."
        )

    try:
        normalized_severity = FindingSeverity(severity)
    except (ValueError, TypeError):
        raise ValueError(
            f"Risk rule '{rule_id}' has an invalid severity: {severity!r}"
        ) from None

    return {
        "points": points,
        "severity": normalized_severity,
    }


# ---------------------------------------------------------------------
# 2. Group repeated findings
# ---------------------------------------------------------------------

def _group_findings(
    checks: list[VerificationCheck],
) -> dict[str, list[VerificationCheck]]:
    """Group configured findings by rule ID.

    A rule contributes once even if multiple checks trigger it.
    All matching checks remain available as supporting evidence.
    """

    grouped: dict[str, list[VerificationCheck]] = defaultdict(list)

    for check in checks:

        if check.status not in FINDING_STATUSES:
            continue

        if check.rule_id not in RISK_RULES:
            continue

        grouped[check.rule_id].append(check)

    return dict(grouped)


# ---------------------------------------------------------------------
# 3. Build explainable risk contributions
# ---------------------------------------------------------------------

def _build_contribution(
    rule_id: str,
    findings: list[VerificationCheck],
) -> RiskContribution:
    """Build one contribution for a triggered rule."""

    config = _get_rule_config(rule_id)

    if config is None:
        raise ValueError(
            f"Cannot build contribution for unknown rule: {rule_id}"
        )

    descriptions = list(
        dict.fromkeys(
            check.description.strip()
            for check in findings
            if check.description and check.description.strip()
        )
    )

    check_names = list(
        dict.fromkeys(
            check.check_name.strip()
            for check in findings
            if check.check_name and check.check_name.strip()
        )
    )

    reason = (
        " ".join(descriptions)
        if descriptions
        else f"Rule '{rule_id}' was triggered."
    )

    related_check = (
        "; ".join(check_names)
        if check_names
        else rule_id
    )

    return RiskContribution(
        rule_id=rule_id,
        points=config["points"],
        severity=config["severity"],
        reason=reason,
        related_check=related_check,
    )


# ---------------------------------------------------------------------
# 4. Sort contributions consistently
# ---------------------------------------------------------------------

def _sort_contributions(
    contributions: list[RiskContribution],
) -> list[RiskContribution]:
    """Sort contributions by highest points and then rule ID."""

    return sorted(
        contributions,
        key=lambda item: (
            -item.points,
            item.rule_id,
        ),
    )


# ---------------------------------------------------------------------
# 5. Calculate final score
# ---------------------------------------------------------------------

def _calculate_score(
    contributions: list[RiskContribution],
) -> tuple[int, int]:
    """Calculate the uncapped total and bounded review-priority score."""

    raw_total = sum(
        contribution.points
        for contribution in contributions
    )

    final_score = min(
        MAX_RISK_SCORE,
        raw_total,
    )

    return raw_total, final_score


# ---------------------------------------------------------------------
# 6. Assign risk category
# ---------------------------------------------------------------------

def _get_category(score: int) -> str:
    """Return the configured category for a score from 0 to 100."""

    if not 0 <= score <= MAX_RISK_SCORE:
        raise ValueError(
            f"Risk score must be between 0 and {MAX_RISK_SCORE}."
        )

    for category, bounds in RISK_THRESHOLDS.items():

        if (
            not isinstance(bounds, tuple)
            or len(bounds) != 2
        ):
            raise ValueError(
                f"Invalid threshold configuration for '{category}'."
            )

        lower, upper = bounds

        if (
            not isinstance(lower, int)
            or not isinstance(upper, int)
            or lower > upper
        ):
            raise ValueError(
                f"Invalid threshold range for '{category}': {bounds!r}"
            )

        if lower <= score <= upper:
            return category

    raise ValueError(
        f"No risk category configured for score {score}. "
        "Check RISK_THRESHOLDS for gaps."
    )


# ---------------------------------------------------------------------
# 7. Generate human-readable explanation
# ---------------------------------------------------------------------

def _build_explanation(
    score: int,
    raw_total: int,
    contributions: list[RiskContribution],
) -> str:
    """Explain the score and the rules contributing to it."""

    if not contributions:
        return (
            "No configured rule was triggered. "
            "This does not establish that the document is authentic. "
            "The score ranks documents for review; "
            "it is not a fraud probability."
        )

    parts = ", ".join(
        f"{item.rule_id} (+{item.points})"
        for item in contributions
    )

    explanation = (
        f"Review priority {score}/100: {parts}."
    )

    if raw_total > MAX_RISK_SCORE:
        explanation += (
            f" Raw total was {raw_total}; "
            f"Capped at {MAX_RISK_SCORE}."
        )

    explanation += (
        " The score ranks documents for review; "
        "it is not a fraud probability."
    )

    return explanation


# ---------------------------------------------------------------------
# 8. Main risk assessment function
# ---------------------------------------------------------------------

def assess_risk(
    checks: list[VerificationCheck],
) -> RiskAssessment:
    """Calculate an explainable document review-priority assessment.

    Workflow:
        1. Filter checks to finding statuses.
        2. Ignore rules not present in the risk configuration.
        3. Group findings by rule ID.
        4. Generate one contribution per unique rule.
        5. Sort contributions deterministically.
        6. Calculate and cap the total score.
        7. Assign a configured risk category.
        8. Generate a human-readable explanation.

    Args:
        checks: Verification checks generated by the verification engine.

    Returns:
        RiskAssessment containing score, category, contributions and
        explanation.

    Important:
        This is a review-priority indicator, not a fraud probability
        or a document authenticity verdict.
    """

    if not isinstance(checks, list):
        raise TypeError(
            "checks must be a list of VerificationCheck objects."
        )

    grouped = _group_findings(checks)

    contributions = [
        _build_contribution(rule_id, findings)
        for rule_id, findings in grouped.items()
    ]

    contributions = _sort_contributions(contributions)

    raw_total, score = _calculate_score(contributions)

    category = _get_category(score)

    explanation = _build_explanation(
        score,
        raw_total,
        contributions,
    )

    return RiskAssessment(
        score=score,
        category=category,
        contributions=contributions,
        explanation=explanation,
    )
