"""LM-free open CTC prefix beam; complete output alphabet, no target list."""
from __future__ import annotations
import math
import numpy as np

NEG=-math.inf
def _add(a,b):
    if a==NEG:return b
    if b==NEG:return a
    if a<b:a,b=b,a
    return a+math.log1p(math.exp(b-a))

def prefix_beam(log_probs,beam=32,blank=0):
    """Rank (prefix, log mass in retained search) with stable lexical ties.

    Pruned mass is not recovered. Use exact CTC NLL on any chosen complete
    sequence if a calibrated sequence likelihood is needed. No language model.
    """
    lp=np.asarray(log_probs,dtype=np.float64)
    if lp.ndim!=2 or min(lp.shape)<1 or type(beam) is not int or beam<1 or type(blank) is not int or not 0<=blank<lp.shape[1] or not np.isfinite(lp).all():raise ValueError("invalid beam inputs")
    cur={(): (0.,NEG)}
    for frame in lp.tolist():
        nxt={}
        for pre,(pb,pn) in cur.items():
            total=_add(pb,pn)
            a,b=nxt.get(pre,(NEG,NEG))
            nxt[pre]=(_add(a,total+frame[blank]),b)
            last=pre[-1] if pre else None
            for c,q in enumerate(frame):
                if c==blank:continue
                if c==last:
                    a,b=nxt.get(pre,(NEG,NEG));nxt[pre]=(a,_add(b,pn+q))
                    val=pb+q
                else:val=total+q
                if val==NEG:continue
                key=pre+(c,);a,b=nxt.get(key,(NEG,NEG));nxt[key]=(a,_add(b,val))
        cur=dict(sorted(nxt.items(),key=lambda z:(-_add(*z[1]),z[0]))[:beam])
    return [(k,_add(*v)) for k,v in sorted(cur.items(),key=lambda z:(-_add(*z[1]),z[0]))]
