"""Token-preserving phonetic-feature edit distance with explicit unknown cost."""
from __future__ import annotations

def feature_edit(ref,pred,mode="hamming"):
    """Unit ins/del, normalized feature substitution, unknown costs one.

    Each token is a vector of {-1,0,1}, or None (unparsed).  None never
    matches, including another None. This avoids silently dropping symbols.
    Return unnormalized cost in phonetic token units; caller divides by ref count.
    """
    if mode not in ("hamming","half_unspecified"):raise ValueError("invalid mode")
    vectors=[x for a in (ref,pred) for x in a if x is not None]
    dims={len(x) for x in vectors}
    if len(dims)>1 or (dims and min(dims)==0) or any(k not in (-1,0,1) for x in vectors for k in x):raise ValueError("invalid feature vectors")
    def sub(a,b):
        if a is None or b is None:return 1.
        if mode=="hamming":return sum(x!=y for x,y in zip(a,b))/len(a)
        return sum(abs(x-y) for x,y in zip(a,b))/(2*len(a))
    row=list(range(len(pred)+1))
    for i,a in enumerate(ref,1):
        nxt=[float(i)]
        for j,b in enumerate(pred,1):nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+sub(a,b)))
        row=nxt
    return float(row[-1])
