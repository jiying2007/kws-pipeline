"""Leave-one-source-out ordinal teacher targets from aligned ordinary-text groups.

Log odds are conditional on a fixed pair of distinct reference sequences; they
are not calibrated word probabilities and do not grant training admission.
"""
import math

def leave_one_source_targets(source_margins, *, scale=5.0):
    """Each source's target uses only the other sources; missing evidence abstains."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("positive finite scale required")
    if not isinstance(source_margins, dict) or len(source_margins) < 3:
        raise ValueError("at least three distinct source keys required")
    for key, value in source_margins.items():
        if not isinstance(key, str) or not key:
            raise ValueError("invalid source identity")
        if value is not None and not math.isfinite(value):
            raise ValueError("nonfinite margin")
    result = {}
    for key in source_margins:
        others = [x for k, x in source_margins.items() if k != key]
        if any(x is None for x in others):
            result[key] = None
        else:
            # Median for three or more peers; no single peer dominates.
            vals = sorted(max(-60.0,min(60.0,x/scale)) for x in others)
            n = len(vals)
            v = (vals[(n-1)//2] + vals[n//2])/2
            result[key] = 1/(1+math.exp(-v))
    return result
