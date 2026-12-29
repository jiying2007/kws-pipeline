"""Conservative ordinary-label training confidence weights; not truth or acceptance."""
def evidence_weight(*, strict, weak, omitted, body_agreement):
    vals=(strict,weak,omitted,body_agreement)
    if any(type(v) is not bool for v in vals):raise ValueError('explicit booleans required')
    if omitted:return 1. if body_agreement else 0.
    return 1. if strict else .35 if weak else 0.
