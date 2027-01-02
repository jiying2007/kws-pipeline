"""All-label same-span, same-segment-count partition.
Uniform labels and positive integer compositions; not a natural speech model.
Conditional query mass exactly normalized over all C^U ordered label strings."""
import numpy as np,math
def free_windows(lp,ends,n,u):
    if not 1<=u<=n or (ends<n).any():raise ValueError('geometry')
    if not len(ends):return np.empty(0)
    x=np.asarray(lp,dtype=np.float64)[ends[:,None]-n+np.arange(n)[None,:]]
    c=np.concatenate([np.zeros((len(x),1,x.shape[-1])),np.cumsum(x,axis=1)],1)
    v=np.logaddexp.reduce(c,axis=-1);v[:,0]=-np.inf
    for j in range(1,u):
        a=np.logaddexp.accumulate(v[:,:-1,None]-c[:,:-1],axis=1)
        zz=c[:,1:]+a;v=np.c_[np.full(len(x),-np.inf),np.logaddexp.reduce(zz,axis=-1)];v[:,:j+1]=-np.inf
    return (v[:,-1]-math.log(math.comb(n-1,u-1)))/n
def score_bank(lp,ends,Q,raw,rawbin):
    # Joint posterior conditioning on same physical winner and segment count,
    # shared across queries of identical U and raw-selected N.
    output=np.full_like(raw,-1e6,dtype=np.float64);calls=0
    for u in sorted(set(map(len,Q))):
        cols=np.array([i for i,q in enumerate(Q)if len(q)==u]);qraw=raw[:,cols];qbin=rawbin[:,cols]
        for j,m in enumerate((4,6,8,10)):
            n=u*m;v=(qraw>-1e5)&(qbin==j);ee=np.flatnonzero(v.any(1))
            for k in range(0,len(ee),64):
                ix=ee[k:k+64];z=free_windows(lp,ends[ix],n,u);calls+=len(ix)
                a=output[np.ix_(ix,cols)];a[v[ix]]=np.repeat(z[:,None],len(cols),axis=1)[v[ix]];output[np.ix_(ix,cols)]=a
    valid=raw>-1e5
    if (output[valid]<raw[valid]-1e-8).any()or not np.array_equal(output>-1e5,valid):raise ValueError('partition upper bound')
    margin=np.minimum(0.,raw-output);frame=raw+margin
    lens=np.array([len(q)for q in Q]);perphone=raw+margin*np.take(np.array([4,6,8,10]),rawbin)
    frame[~valid]=-1e6;perphone[~valid]=-1e6
    return output,frame,perphone,calls
def rerank_bank(lp,ends,Q,lazy=True):
    """Exact background-adjusted max over original four durations, per-phone
    contrast. Raw upper bound, shared free partitions, stable ties."""
    from rerank import stream_grid
    lp=np.asarray(lp,dtype=np.float64);ends=np.asarray(ends,np.int64);raw=np.stack([stream_grid(lp,list(q),ends)for q in Q],1);order=np.argsort(-raw,axis=2,kind='stable');j=order[:,:,0].copy();best=np.full(raw.shape[:2],-1e6);first=best.copy();memo={};calls=0
    for rank in range(4):
        k=order[:,:,rank];up=np.take_along_axis(raw,k[:,:,None],2)[:,:,0];active=(up>-1e5)
        if lazy:active&=(up>=best)
        for u in sorted(set(map(len,Q))):
            cols=np.array([i for i,q in enumerate(Q)if len(q)==u])
            for jj,m in enumerate((4,6,8,10)):
                v=active[:,cols]&(k[:,cols]==jj);ix=np.flatnonzero(v.any(1));n=u*m
                if not len(ix):continue
                key=(u,n);mem=memo.setdefault(key,np.full(len(ends),np.nan));missing=ix[np.isnan(mem[ix])]
                for i in range(0,len(missing),64):
                    ee=missing[i:i+64];mem[ee]=free_windows(lp,ends[ee],n,u);calls+=len(ee)
                z=up[np.ix_(ix,cols)]+np.minimum(0.,up[np.ix_(ix,cols)]-mem[ix,None])*m
                old=best[np.ix_(ix,cols)];oj=j[np.ix_(ix,cols)];act=v[ix];better=act&((z>old)|((z==old)&(jj<oj)));old[better]=z[better];oj[better]=jj;best[np.ix_(ix,cols)]=old;j[np.ix_(ix,cols)]=oj
                if rank==0:
                    a=first[np.ix_(ix,cols)];a[act]=z[act];first[np.ix_(ix,cols)]=a
    if (best+1e-9<first).any():raise ValueError('ranking')
    return first,best,j,calls
def sparse_score_bank(lp,ends,Q,raw,rawbin,log_threshold):
    """Callback-equivalent at one fixed cut, since free-adjusted score <= raw.
    Values below cut are deliberately not returned as diagnostic scores."""
    r=np.where(raw>=log_threshold,raw,-1e6)
    return score_bank(lp,ends,Q,r,rawbin)
