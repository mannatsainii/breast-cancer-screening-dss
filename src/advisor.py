"""Advisor module: a small rule-based expert system.

It takes the model's prediction and confidence and applies IF-THEN rules to
produce a risk level and a recommendation. Rules are checked top to bottom and
the first one that matches is used. Every answer states which rule fired, so the
decision can always be explained.
"""

LOW_CONFIDENCE = 0.70
HIGH_CONFIDENCE = 0.90


def recommend(label, confidence):
    """Return (rule_id, risk_level, advice) for a prediction.

    label      -- "Malignant" or "Benign"
    confidence -- how sure the model is, between 0.0 and 1.0
    """
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if label not in ("Malignant", "Benign"):
        raise ValueError("label must be 'Malignant' or 'Benign'")

    # R1: the model is unsure, so do not trust it either way
    if confidence < LOW_CONFIDENCE:
        return "R1", "INCONCLUSIVE", "Result is unclear. Repeat the test and consult a doctor."
    # R2: sure that it is cancer
    if label == "Malignant" and confidence >= HIGH_CONFIDENCE:
        return "R2", "URGENT", "Strong sign of malignancy. Refer to a specialist immediately."
    # R3: probably cancer
    if label == "Malignant":
        return "R3", "HIGH", "Likely malignant. Schedule further tests (biopsy) soon."
    # R4: sure that it is not cancer
    if confidence >= HIGH_CONFIDENCE:
        return "R4", "LOW", "Likely benign. Continue routine yearly screening."
    # R5: probably not cancer
    return "R5", "MODERATE", "Probably benign. Follow-up check in 3 to 6 months."
