"""Exact same-window deletion competition ranking. Raw upper bound screens
unneeded deletion evaluations. Tie: lower duration index."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1356_ownership'))
from ownership import stream_grid,exact_windows
D=(4,6,8,10)
def evaluate(lp,q,ends,lazy=True):
    lp=np.asarray(lp,dtype=np.float64);q=list(q);ends=np.asarray(ends,np.int64);raw=stream_grid(lp,q,ends);rj=raw.argmax(1);rv=raw.max(1);j=rj.copy();first=rv.copy();best=np.full(len(ends),-1e6);ncalc=0;valid=raw>-1e5
    if len(q)!=3:return dict(raw=rv,raw_first=rv,rerank=rv,raw_bin=rj,rerank_bin=rj,valid_cells=int(valid.sum()),evaluated_cells=0)
    grid=np.full_like(raw,-1e6);order=np.argsort(-raw,axis=1,kind='stable')
    for rank in range(4):
        kcol=order[:,rank];upper=raw[np.arange(len(ends)),kcol];v=(upper>-1e5)
        if lazy:v&=(upper>=best)
        for k,m in enumerate(D):
            ix=np.flatnonzero(v&(kcol==k));n=m*3
            if not len(ix):continue
            dd=np.max([exact_windows(lp,q[:a]+q[a+1:],ends[ix],n)for a in range(3)],axis=0)
            z=raw[ix,k]+np.minimum(0.,raw[ix,k]-dd);grid[ix,k]=z;ncalc+=len(ix)
            better=(z>best[ix])|((z==best[ix])&(k<j[ix]));w=ix[better];best[w]=z[better];j[w]=k
            if rank==0:first[ix]=z
    if (best+1e-10<first).any():raise ValueError('upper order')
    return dict(raw=rv,raw_first=first,rerank=best,raw_bin=rj,rerank_bin=j,valid_cells=int(valid.sum()),evaluated_cells=ncalc)
