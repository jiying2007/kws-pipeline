"""Two-row paired log odds decomposition, diagnostic not calibration."""
import math
def decompose(positive_margin, negative_margin):
    """Both arguments are margins in favor of their own intended reference."""
    if positive_margin is None or negative_margin is None:
        return None
    if not math.isfinite(positive_margin) or not math.isfinite(negative_margin):
        raise ValueError("finite margins required")
    # positive margin = discrimination + bias; negative = discrimination - bias
    d=(positive_margin+negative_margin)/2
    b=(positive_margin-negative_margin)/2
    return {"discrimination":d,"bias":b,"both_correct":positive_margin>0 and negative_margin>0,
            "ordered":d>0,"bias_limited":d>0 and not (positive_margin>0 and negative_margin>0)}
