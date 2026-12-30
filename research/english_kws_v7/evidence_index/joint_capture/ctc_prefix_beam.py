"""Unconstrained CTC prefix beam; blank/nonblank states retained separately."""
import math
import numpy as np
NEG=-math.inf
def add(a,b):
    if a==NEG:return b
    if b==NEG:return a
    m=max(a,b);return m+math.log1p(math.exp(-abs(a-b)))
def decode(lp,width=32,blank=0):
    lp=np.asarray(lp,dtype=float)
    if lp.ndim!=2 or not 0<=blank<lp.shape[1] or width<1 or np.isnan(lp).any() or np.isposinf(lp).any():raise ValueError('invalid log probabilities')
    beams={(): (0.,NEG)}
    for row in lp:
        nxt={}
        def put(k,a,b):
            x,y=nxt.get(k,(NEG,NEG));nxt[k]=(add(x,a),add(y,b))
        for p,(pb,pn) in beams.items():
            total=add(pb,pn);put(p,total+row[blank],NEG)
            for c in range(len(row)):
                if c==blank:continue
                if p and p[-1]==c:
                    put(p,NEG,pn+row[c]);put(p+(c,),NEG,pb+row[c])
                else:put(p+(c,),NEG,total+row[c])
        beams=dict(sorted(nxt.items(),key=lambda kv:(-add(*kv[1]),kv[0]))[:width])
    return [(p,add(*v)) for p,v in sorted(beams.items(),key=lambda kv:(-add(*kv[1]),kv[0]))]
def edit(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        c=[i]
        for j,y in enumerate(b,1):c.append(min(d[j]+1,c[-1]+1,d[j-1]+(x!=y)))
        d=c
    return d[-1]
