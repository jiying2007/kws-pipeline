"""A same-body PCM counterfactual with invariant physical sample clock."""
import numpy as np
def pair_prefix_body(prefixes,body,*,hop=320,lead=3200,gap=1280,tail=8000):
    if len(prefixes)!=2 or any(np.asarray(p).ndim!=1 or len(p)==0 for p in prefixes) or np.asarray(body).ndim!=1 or len(body)==0 or min(hop,lead,gap,tail)<=0:
        raise ValueError("invalid PCM or geometry")
    if any(np.asarray(x).dtype!=np.int16 for x in (*prefixes,body)):
        raise ValueError("exact int16 PCM required")
    onset=((max(map(len,prefixes))+lead+gap+hop-1)//hop)*hop
    out=[]
    for prefix in (*prefixes,None):
        p=np.zeros(onset,np.int16)
        if prefix is not None:p[-gap-len(prefix):-gap]=prefix
        out.append(np.r_[p,body,np.zeros(tail,np.int16)])
    return onset,out
def conditional_intersection(rows):
    """Exactly one result per acoustic root; absence of evidence is not truth."""
    if not rows or len({r[0]for r in rows})!=len(rows):
        raise ValueError("unique roots expected")
    return all(bool(r[1])for r in rows)
