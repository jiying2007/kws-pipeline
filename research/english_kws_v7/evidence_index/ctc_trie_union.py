"""Exact mass of disjoint CTC-collapsed sequences in a prefix trie.
Distinct variants are unioned rather than averaged or duplicated.
"""
import numpy as np

def union_roles(logp,roles):
    x=np.asarray(logp,float)
    if x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all():raise ValueError("invalid emissions")
    nodes=[(-1,0)];child={};term=[];seen=set()
    for role in roles:
        unique={tuple(p) for p in role}
        if not unique or seen&unique:return None
        seen.update(unique);ends=[]
        for q in sorted(unique):
            n=0
            for token in q:
                if not isinstance(token,(int,np.integer))or not 0<token<x.shape[1]:raise ValueError("invalid token")
                k=(n,int(token))
                if k not in child:child[k]=len(nodes);nodes.append(k)
                n=child[k]
            ends.append(n)
        term.append(ends)
    if not term:raise ValueError("no roles")
    par=np.array([n[0]for n in nodes]);tok=np.array([n[1]for n in nodes]);N=len(nodes)
    same=tok[1:]==tok[par[1:]]
    B=np.full(N,-np.inf);C=B.copy();B[0]=0.
    for frame in x:
        b=np.logaddexp(B,C)+frame[0]
        c=np.full(N,-np.inf)
        incoming=np.where(same,B[par[1:]],np.logaddexp(B[par[1:]],C[par[1:]]))
        c[1:]=np.logaddexp(C[1:],incoming)+frame[tok[1:]]
        B,C=b,c
    out=[]
    for ids in term:
        m=np.logaddexp(B[ids],C[ids]);u=float(np.logaddexp.reduce(m));r=int(np.isfinite(m).sum())
        out.append(dict(strings=len(ids),reachable=r,union=u if np.isfinite(u)else None,mean=u-np.log(len(ids))if r else None))
    return out
