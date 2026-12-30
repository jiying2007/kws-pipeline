"""Generic exact CTC lexical foil & matched-control validation, no keyword data."""
def validate_triplet(query,foil,control,classes):
    q,b,c=map(tuple,(query,foil,control))
    if len(q)!=len(b) or len(q)!=len(c) or len({q,b,c})!=3:
        raise ValueError('not distinct equal-length paths')
    p=[i for i,(x,y) in enumerate(zip(q,b)) if x!=y]
    z=[i for i,(x,y) in enumerate(zip(q,c)) if x!=y]
    if len(p)!=1 or p!=z:raise ValueError('unmatched replacement position')
    i=p[0]
    if b[i] not in classes or c[i] not in classes or classes[b[i]]!=classes[c[i]]:
        raise ValueError('unmatched substitution class')
    return i

def audit_exact(beam,query,foil,control,classes):
    i=validate_triplet(query,foil,control,classes)
    ranks=[j for j,p in enumerate(beam) if tuple(p)==tuple(foil)]
    if len(ranks)!=1:raise ValueError('foil not a unique exact decoded path')
    return i,ranks[0]
