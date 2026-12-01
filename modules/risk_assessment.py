def calculate_risk(validation):
    """
    Review-priority score based on explicit rules.
    This is NOT a fraud probability or authenticity verdict.
    """
    weights = {
        "Readable text extracted": 20,
        "Text available across pages": 10,
        "QR code presence": 15,
        "Stamp-like mark presence": 15,
        "Signature-like mark presence": 15,
        "Date-like value": 10,
    }
    score = 0
    reasons = []
    for check in validation["checks"]:
        if check["status"] == "fail":
            points = weights.get(check["name"], 10)
            score += points
            reasons.append(f"{check['name']}: {check['details']}")
        elif check["status"] == "warning":
            # Only text extraction and cross-page extraction warnings contribute.
            if check["name"] in ("Readable text extracted", "Text available across pages"):
                points = weights.get(check["name"], 0)
                score += points
                reasons.append(f"{check['name']}: {check['details']}")

    score = min(100, score)
    level = "Low" if score <= 20 else "Medium" if score <= 50 else "High"
    summary = (
        "No major configured checks failed. This does not prove authenticity."
        if not reasons else
        "Review is recommended because one or more configured checks need attention."
    )
    return {"score": score, "level": level, "summary": summary, "reasons": reasons}
