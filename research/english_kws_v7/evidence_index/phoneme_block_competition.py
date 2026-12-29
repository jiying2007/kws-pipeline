"""Exact CTC pronunciation hypotheses over ordered phoneme blocks.
A phoneme can expand to several acoustic-model tokens (e.g. diphthong).
Whole-block deletion/substitution preserves that distinction.
"""
import itertools
import numpy as np
from numpy_native_trainability import ctc_loss_gradient

def paths(blocks):
    if not blocks:return [()]
    b=[]
    for block in blocks:
        a=sorted(set(tuple(v)for v in block))
        if not a or any(not x or any(not isinstance(k,(int,np.integer))or k<1 for k in x)for x in a):raise ValueError('invalid phoneme block')
        b.append(a)
    return sorted(set(tuple(itertools.chain.from_iterable(p))for p in itertools.product(*b)))

def logmass(logp,blocks):
    p=np.asarray(logp,float)
    if p.ndim!=2 or not len(p)or np.isnan(p).any()or np.isposinf(p).any():raise ValueError('invalid log posterior')
    z=paths(blocks);s=[]
    for y in z:
        if any(k>=p.shape[1]for k in y):raise ValueError('token outside vocabulary')
        if len(y)+sum(x==v for x,v in zip(y,y[1:]))>len(p):s.append(-np.inf);continue
        s.append(-ctc_loss_gradient(p,list(y))[0] if y else float(p[:,0].sum()))
    return float(np.logaddexp.reduce(s)-np.log(len(z)))

def position_competition(logp,blocks,alternatives):
    """Per-position leave-one-phoneme-out candidates; one hypothesis mass
    per alternative block, uniform over alternative token paths. Not a
    calibrated posterior or ground-truth boundary."""
    if len(blocks)!=len(alternatives):raise ValueError('wrong alternatives')
    base=logmass(logp,blocks);out=[]
    for i,alts in enumerate(alternatives):
        deletion=logmass(logp,blocks[:i]+blocks[i+1:]);scores={}
        for k,b in alts.items():
            if set(map(tuple,b))==set(map(tuple,blocks[i])):raise ValueError('alternative equals canonical')
            scores[k]=logmass(logp,blocks[:i]+[b]+blocks[i+1:])
        out.append(dict(position=i,canonical=base,deletion=deletion,substitutions=scores))
    return out
