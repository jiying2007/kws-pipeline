"""Matched complementary nested/crossed family–renderer allocations.

Two renderers, two source-specific voice slots each. Voice slot indices
are not cross-renderer speaker identities. No labels or metrics enter selection.
"""
def matched_allocations(families):
    ids=tuple(families)
    if not ids or len(ids)%4 or len(set(ids))!=len(ids):
        raise ValueError('nonempty unique family IDs in blocks of four required')
    nested=((0,1),(0,1),(2,3),(2,3))
    crossed=((0,2),(1,3),(0,3),(1,2))
    out={}
    for name,pattern in (('nested',nested),('crossed',crossed)):
        for flip in (0,1):
            arm={}
            for i,g in enumerate(ids):
                pair=pattern[(i+i//4)%4]
                arm[g]=tuple(j for j in range(4) if j not in pair) if flip else pair
            out[f'{name}{flip}']=arm
    return out
