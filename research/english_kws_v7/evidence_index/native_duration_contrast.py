"""Controlled duration vectors for paired synthetic phone sequences.

The vectors describe generator-internal timing, not measured phonetic truth.
No training admission or acceptance follows from vector validity.
"""
import numpy as np

def matched_duration_arms(left,right,critical,neighbor):
    left=np.asarray(left); right=np.asarray(right)
    if left.dtype!=np.int64 or right.dtype!=np.int64 or left.shape!=right.shape or left.ndim!=1:
        raise ValueError("duration shape or type")
    if np.any(left<0) or np.any(right<0) or not np.array_equal(left==0,right==0):
        raise ValueError("different native zero mask")
    if not (0<critical<len(left)-1 and 0<neighbor<len(left)-1 and abs(critical-neighbor)==1):
        raise ValueError("invalid critical and adjacent sounded token")
    midpoint=np.rint((left+right)/2).astype(np.int64)
    if midpoint[critical]<2 or midpoint[neighbor]<1:
        raise ValueError("insufficient sounded duration")
    short=midpoint.copy();short[critical]-=1
    long=short.copy();long[critical]+=2
    sham=short.copy();sham[neighbor]+=2
    if not np.all((short==0)==(long==0)) or not np.all((short==0)==(sham==0)):
        raise ValueError("intervention activated silent token")
    return short,long,sham

def native_span16k(duration,position,prefix_samples=3200):
    d=np.asarray(duration)
    if d.ndim!=1 or d.dtype!=np.int64 or np.any(d<0) or not 0<=position<len(d) or d[position]==0:
        raise ValueError("invalid duration vector or position")
    # Round absolute boundaries once; do not sum individually rounded tokens.
    return (prefix_samples+round(int(d[:position].sum())*256*2/3),
            prefix_samples+round(int(d[:position+1].sum())*256*2/3))

def local_margin(logp,clock,span,target,foil,tolerance=320):
    p=np.asarray(logp); t=np.asarray(clock)
    if p.ndim!=2 or t.shape!=(len(p),) or not np.isfinite(p).all() or not np.all(np.diff(t)>0):
        raise ValueError("invalid posterior or clock")
    if span[0]>=span[1] or tolerance<0 or target==foil or not 0<=min(target,foil)<=max(target,foil)<p.shape[1]:
        raise ValueError("invalid interval or contrast")
    idx=np.flatnonzero((t>=span[0]-tolerance)&(t<=span[1]+tolerance))
    if not len(idx):raise ValueError("no observed frame")
    x=p[idx]; peak=int(np.argmax(x[:,target]))
    margin=float(np.max(x[:,target])-np.max(x[:,foil]))
    prob=float(np.exp(x[peak,target]));top=int(np.argmax(x[peak]))
    return margin,prob,top,margin>.1 and prob>=.30 and top==target
