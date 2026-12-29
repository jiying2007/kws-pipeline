"""Cross-root support contract. No conversion of observer agreement to truth."""
def qualify(rows):
    """Rows: (family,role,root,conditional). Require distinct roots, all support.
    Missing or duplicate roots are errors, not synthetic evidence.
    """
    groups={}
    for g,role,root,support in rows:
        if type(support)is not bool or not root:raise ValueError('invalid row')
        d=groups.setdefault((g,role),{})
        if root in d:raise ValueError('duplicate root')
        d[root]=support
    if not groups or any(len(d)!=2 for d in groups.values()):raise ValueError('expected two roots for each role')
    return {k:all(d.values())for k,d in groups.items()}
def effective_weight(arm,support):
    if arm not in ('intent','qualified')or type(support)is not bool:raise ValueError('invalid arm')
    return float(arm=='intent' or support)
