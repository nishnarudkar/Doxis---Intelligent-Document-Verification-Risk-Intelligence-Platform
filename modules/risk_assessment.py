
def calculate_risk(validation):
    """
    Explainable document review-priority scoring.

    This is NOT a fraud probability or authenticity verdict.
    """

    weights = {
        "Readable text extracted": 10,
        "Text available across pages": 5,
        "QR code presence": 10,
        "Stamp-like mark presence": 10,
        "Signature-like mark presence": 10,
        "Date-like value": 5,
        "Document ID consistency": 20,
        "Date consistency": 15,
        "Amount consistency": 20,
        "QR data consistency": 10,
        "PDF metadata review": 10,
    }

    checks = validation.get("checks", []) if isinstance(validation, dict) else []

    score = 0
    reasons = []
    recommendations = []

    for check in checks:
        if not isinstance(check, dict):
            continue

        name = check.get("name", "Unknown check")
        status = check.get("status", "warning")
        details = check.get("details", "No details available.")

        points = 0

        if status == "fail":
            points = weights.get(name, 5)

        elif status == "warning":
            # Optional missing visual elements do not increase risk.
            if name in (
                "Readable text extracted",
                "Text available across pages",
                "Date-like value",
                "Document ID consistency",
                "Date consistency",
                "Amount consistency",
                "QR data consistency",
                "PDF metadata review",
            ):
                points = weights.get(name, 0) // 2

        score += points

        if points > 0:
            reasons.append({
                "check": name,
                "points": points,
                "details": details,
                "status": status,
            })

            if status == "fail":
                recommendations.append(
                    f"Investigate: {name}."
                )
            else:
                recommendations.append(
                    f"Review: {name}."
                )

    score = min(100, score)

    if score <= 24:
        level = "Low"
        summary = "No major issues were identified by the configured checks."
    elif score <= 49:
        level = "Moderate"
        summary = "Some issues require manual review."
    elif score <= 74:
        level = "High"
        summary = "Multiple important checks require investigation."
    else:
        level = "Critical"
        summary = "Significant inconsistencies require immediate review."

    if not recommendations:
        recommendations.append(
            "No additional action indicated by the configured checks."
        )

    return {
        "score": score,
        "level": level,
        "summary": summary,
        "reasons": reasons,
        "recommendations": recommendations,
        "disclaimer": (
            "This score indicates review priority only. "
            "It does not establish fraud or document authenticity."
        ),
    }
