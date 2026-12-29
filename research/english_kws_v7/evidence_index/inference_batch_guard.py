"""Fail-closed offline inference batching guard for variable-length encoders."""
from math import isfinite
def parity_pass(rows, *, tolerance=1e-4):
    """Each row is a singleton/batch comparison over the entire valid range."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("finite nonnegative tolerance required")
    rows=list(rows)
    if not rows:
        return False
    for row in rows:
        err=row.get("max_abs")
        if (row.get("same_length") is not True or row.get("same_greedy") is not True
                or not isinstance(err,(int,float)) or isinstance(err,bool)
                or not isfinite(err) or err < 0 or err > tolerance):
            return False
    return True

def safe_batch_size(mixed_length_comparisons, requested, *, tolerance=1e-4):
    """Fall back to singleton unless valid-range mixed-length parity was shown."""
    if not isinstance(requested,int) or isinstance(requested,bool) or requested < 1:
        raise ValueError("positive integer batch size required")
    rows=list(mixed_length_comparisons)
    lengths={row.get("feat") for row in rows}
    if None in lengths or len(lengths) < 2:
        return 1
    return requested if parity_pass(rows,tolerance=tolerance) else 1
