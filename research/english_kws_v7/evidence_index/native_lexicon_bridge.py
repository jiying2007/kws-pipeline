"""Text-only monotonic pronunciation bridge between stressed ARPABET and native phones.

The model learns from two pinned written pronunciation dictionaries, not from
audio or speaker labels. Its output is a pronunciation hypothesis, not truth.
"""
from collections import Counter, defaultdict

def _edit(a,b):
    x=list(range(len(b)+1))
    for i,u in enumerate(a,1):
        y=[i]
        for j,v in enumerate(b,1):
            y.append(min(x[j]+1,y[-1]+1,x[j-1]+(u!=v)))
        x=y
    return x[-1]

def base_phone(p):
    return p[:-1] if p and p[-1] in '012' else p

def align_phones(src,dst,prior,max_emit=3):
    """Deterministic minimum-edit monotonic alignment to predeclared prior.

    One source phone may emit 0..max_emit native phones. No audio data,
    no held-label adaptation. A tie prefers prior-compatible boundaries.
    """
    if not src or not dst or type(max_emit) is not int or max_emit<1 or any(base_phone(p) not in prior for p in src):
        raise ValueError('missing pronunciation mapping')
    x={(0,0):(0,0,())}
    for i,p in enumerate(src):
        opts=prior[base_phone(p)]
        if not opts or any(not q for q in opts):raise ValueError('empty prior')
        for j in range(len(dst)+1):
            if (i,j) not in x:continue
            v=x[i,j]
            for k in range(min(max_emit,len(dst)-j)+1):
                e=tuple(dst[j:j+k]);cost=min(_edit(e,q) for q in opts)
                # Deterministic preference for emitting a prior-length segment.
                delta=min(abs(k-len(q)) for q in opts)
                z=(v[0]+cost,v[1]+delta,v[2]+(e,))
                key=(i+1,j+k)
                if key not in x or z<x[key]:x[key]=z
    if (len(src),len(dst)) not in x:raise ValueError('unreachable alignment')
    return x[len(src),len(dst)][2]

def context_keys(seq,i):
    p=seq[i];left=base_phone(seq[i-1]) if i else '^';right=base_phone(seq[i+1]) if i+1<len(seq) else '$'
    return (("lr",p,left,right),("l",p,left),("r",p,right),("stress",p),("base",base_phone(p)))

def train_bridge(examples,prior):
    """Train count tables from disjoint dictionary pairs; no acoustic scores."""
    counts=defaultdict(Counter)
    for src,dst in examples:
        seg=align_phones(src,dst,prior)
        for i,a in enumerate(seg):
            for k in set(context_keys(src,i)):counts[k][a]+=1
    return dict(counts)

def bridge_segments(seq,prior,counts,*,minimum_context=4,contextual=True,protected=()):
    """Fixed back-off with optional invariant native segments at critical phones."""
    if not seq or type(minimum_context) is not int or minimum_context<1:raise ValueError('bad decode contract')
    out=[]
    for i,p in enumerate(seq):
        opts=prior.get(base_phone(p))
        if not opts:raise ValueError('unsupported phone')
        if base_phone(p) in protected:
            if len(opts)!=1:raise ValueError("protected phone must have one exact native mapping")
            out.append(tuple(opts[0]));continue
        keys=context_keys(seq,i)
        keys=keys if contextual else keys[-2:]
        chosen=None
        for k in keys:
            c=counts.get(k,{})
            if sum(c.values())>=minimum_context:
                chosen=min(c,key=lambda a:(-c[a],min(_edit(a,b) for b in opts),a));break
        if chosen is None:chosen=tuple(opts[0])
        out.append(tuple(chosen))
    return tuple(out)

def bridge_decode(seq,prior,counts,*,minimum_context=4,contextual=True,protected=()):
    """Fixed back-off; use most frequent segment only (no forced target match)."""
    return tuple(i for a in bridge_segments(seq,prior,counts,minimum_context=minimum_context,contextual=contextual,protected=protected) for i in a)
