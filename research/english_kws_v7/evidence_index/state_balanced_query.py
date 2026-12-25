"""Training-only hard monotone path and state-balanced core soft-min.
The Viterbi path is treated as fixed while differentiating its state means.
This is an auxiliary objective, not an equivalent replacement of the deployed
log-mean-exp over all alignments and not an acoustic phone-boundary label.
"""
import numpy as np

def hard_path(local):
    a=np.asarray(local,dtype=float)
    if a.ndim!=2 or a.shape[1]<1 or a.shape[0]<a.shape[1]or not np.isfinite(a).all():raise ValueError('unreachable alignment')
    T,S=a.shape
    dp=np.full(S,-np.inf);dp[0]=a[0,0];back=np.zeros((T,S),bool)
    for t in range(1,T):
        advance=np.r_[-np.inf,dp[:-1]];choose=advance>dp;back[t]=choose;dp=a[t]+np.maximum(dp,advance)
    path=np.empty(T,dtype=int);s=S-1
    for t in range(T-1,-1,-1):
        path[t]=s
        if t and back[t,s]:s-=1
    if s!=0 or not np.isfinite(dp[-1])or np.any(np.bincount(path,minlength=S)==0):raise ValueError('path failure')
    return path,float(dp[-1])

def core_softmin(local,tau=2.,exclude_edges=True):
    a=np.asarray(local,dtype=float)
    path,_=hard_path(a);T,S=a.shape
    if not np.isfinite(tau)or tau<=0 or (exclude_edges and S<3):raise ValueError('bad softmin contract')
    core=np.arange(1,S-1)if exclude_edges else np.arange(S)
    counts=np.bincount(path,minlength=S)
    means=np.bincount(path,weights=a[np.arange(T),path],minlength=S)/counts
    z=-means[core]/tau;m=z.max();w=np.exp(z-m);w/=w.sum()
    value=-tau*(m+np.log(np.exp(z-m).mean()))
    grad=np.zeros_like(a);weight=np.zeros(S);weight[core]=w/counts[core]
    grad[np.arange(T),path]=weight[path]
    return float(value),grad,path

def core_score(x,path,p,tau=2.):
    from monotonic_query_match import context_indices
    prev,cur,nxt=context_indices(path,43)
    a=np.tanh(x@p['A']+p['b']);e=np.tanh(p['E'][cur]+.5*(p['P'][prev]+p['N'][nxt]))
    local=a@e.T*3;v,g,_=core_softmin(local,tau);g*=12
    da=(g@e)*(1-a*a);de=(g.T@a)*(1-e*e)
    G={k:np.zeros_like(v)for k,v in p.items()};G['A']=x.T@da;G['b']=da.sum(0)
    np.add.at(G['E'],cur,de);np.add.at(G['P'],prev,.5*de);np.add.at(G['N'],nxt,.5*de)
    return 4*v,G
