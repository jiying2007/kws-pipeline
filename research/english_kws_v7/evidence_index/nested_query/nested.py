"""Exact canonical-output mass and nested proposal decomposition.
Neither a word-boundary detector nor a causal model.
"""
import numpy as np

def exact_sequence_mass(prob,query,blank,ignored=()):
    """Collapse raw consecutive repeats, then remove specified symbols; keep exact output."""
    p=np.asarray(prob,float); query=tuple(query); ignored=set(ignored); T,C=p.shape; M=len(query)
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-8):raise ValueError('probabilities')
    if blank in query or set(query)&ignored or blank in ignored or any(not 0<=x<C for x in query):raise ValueError('symbols')
    v=np.zeros((M+1,C));v[0,blank]=1.
    for row in p:
        total=v.sum(1,keepdims=True); fresh=np.maximum(total-v,0.)*row
        w=v*row;w[:,blank]=total[:,0]*row[blank]
        for c in ignored:w[:,c]+=fresh[:,c]
        for k,c in enumerate(query):w[k+1,c]+=fresh[k,c]
        v=w
    return float(v.sum(axis=1)[M])

def nested_partition(base,extended,tol=1e-10):
    """P(extended substring), P(base but no extended substring), P(no base).
    Requires extended pattern contains base; caller verifies pattern inclusion.
    """
    if not 0<=extended<=1+tol or not 0<=base<=1+tol or extended>base+tol:raise ValueError('not nested')
    return np.maximum([base-extended,extended,1-base],0.).tolist()
