"""Exact same-endpoint duration constraints and feasible edge ranges.

No duration or threshold selection. The maximum-minimum score is monotonic
under removal of feasible paths. Forward/backward reachability at a fixed
score cut identifies all feasible duration edges, not one selected backtrack.
"""
import numpy as np
MIN_D=2;MAX_D=18;NEG=-1e4;EPS=1e-9
def segments(e,q):
    x=np.asarray(e,dtype=np.float64)[:,list(q)].T
    c=np.concatenate([np.zeros((len(q),1)),np.cumsum(x,axis=1)],axis=1)
    T=x.shape[1];d=np.arange(MIN_D,MAX_D+1);tt=np.arange(T+1);st=tt[:,None]-d;ok=st>=0;st=st.clip(0)
    s=(c[:,:,None]-c[:,st])/d
    return np.where(ok[None],s,NEG),st,ok,d
def score(e,q,mins=None,all_ends=False):
    u=len(q);mins=[MIN_D]*u if mins is None else mins
    if len(mins)!=u or any(not MIN_D<=n<=MAX_D for n in mins):raise ValueError('duration constraint')
    s,st,ok,d=segments(e,q);v=np.full(len(e)+1,1e4)
    for j,m in enumerate(mins):
        z=np.where(ok & (d[None]>=m),np.minimum(v[st],s[j]),NEG);v=z.max(1)
    return v[1:]if all_ends else float(v[-1])
def feasible(e,q,cut):
    s,st,ok,d=segments(e,q);u=len(q);T=len(e);good=ok[None]&(s>=cut);f=np.zeros((u+1,T+1),np.uint64);f[0]=1
    for j in range(u):f[j+1]=np.sum(np.where(good[j],f[j][st],0),axis=1,dtype=np.uint64)
    b=np.zeros((u+1,T+1),bool);b[u,T]=True;ds=[]
    for j in range(u-1,-1,-1):
        eligible=good[j]&b[j+1,:,None]&(f[j][st]>0)
        ps=np.flatnonzero(eligible.any(0));ds.append([int(d[x])for x in ps])
        # Compute suffix reachability without relying on chosen first optimum.
        ix=np.where(good[j]&b[j+1,:,None]);b[j,st[ix]]=True
    ds=list(reversed(ds));n=int(f[-1,-1])
    if bool(n)!=all(bool(v)for v in ds):raise ValueError('feasible mismatch')
    return dict(paths=n,durations=ds,forced_short=[j for j,v in enumerate(ds)if v==[2]])
