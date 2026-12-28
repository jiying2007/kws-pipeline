"""Fixed sample-clock evaluation, not a keyword detector or stateful retrigger policy."""
from math import isfinite, nextafter, inf


def position(lo, cut, start, end, deadline):
    """Classify evidence support vs a scoring-only half-open rendered interval."""
    if any(type(v) is not int for v in (lo, cut, start, end, deadline)):
        raise ValueError('integer sample indices required')
    if not (0 <= lo < cut and 0 <= start < end and deadline >= 0):
        raise ValueError('invalid support or event')
    if cut <= start or lo >= end:
        return 'absent'
    if cut <= end + deadline:
        return 'associated'
    return 'stale'


def strict_calibration_max(rows):
    """A correct query can be negative evidence only in disjoint windows.
    Rows: (query_is_positive, lo, cut, start, end, deadline, probability).
    Continuous evaluation still needs a separately validated retrigger policy.
    """
    negative = []
    for positive, lo, cut, start, end, deadline, p in rows:
        if type(positive) is not bool or not isfinite(p) or not 0 <= p <= 1:
            raise ValueError('invalid query or probability')
        kind = position(lo, cut, start, end, deadline)
        if not positive or kind == 'absent':
            negative.append(p)
    if not negative:
        raise ValueError('no negative support')
    return nextafter(max(negative), inf)
