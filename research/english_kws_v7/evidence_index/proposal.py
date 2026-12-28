"""Block-bounded causal segment proposals with explicit confirmation timestamps."""
import numpy as np
def block_proposals(distance,block=4):
    d=np.asarray(distance,float)
    if d.ndim!=3 or d.shape[-1]!=2 or block<1 or not isinstance(block,int) or np.isnan(d).any() or np.isneginf(d).any():raise ValueError('invalid scan')
    if np.any(np.isfinite(d)&(np.arange(d.shape[1])[None,:,None]>np.arange(len(d))[:,None,None])):raise ValueError('unavailable candidate')
    out=[]
    for a in range(0,len(d),block):
        e=min(len(d),a+block);v=d[a:e]
        if not np.isfinite(v).any():continue
        k,j,r=np.unravel_index(np.argmin(v),v.shape)
        if j>k+a:raise ValueError('unavailable candidate')
        out.append((int(k+a-j),int(k+a),int(r),int(e-1),float(v[k,j,r])))
    return out

def emit_verified(rows,cut):
    """One confirmed event per proposal block, no overlapping candidates."""
    if not np.isfinite(cut):raise ValueError('bad cutoff')
    last=-1;confirm=-1;out=[]
    for q in rows:
        a,k,r,c,score=q['proposal'];d=np.asarray(q['teacher_distance'],float)
        if not 0<=a<=k<=c or c<=confirm or d.shape!=(2,)or not np.isfinite(d).all():raise ValueError('invalid proposal receipt')
        confirm=c
        role=int(np.argmin(d))
        if d[role]<cut and a>last:
            out.append((a,k,role,c,float(d[role])));last=k
    return out
