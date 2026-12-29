"""Alignment-free CTC collapsed-token moments for the *same observed prefix*.
Not a physical frame alignment or a complete sequence/keyword guarantee.
"""
import numpy as np

def collapsed_counts(logp):
    x=np.asarray(logp,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]<2 or not len(x) or not np.isfinite(x).all():raise ValueError('invalid CTC posterior')
    p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    prev=np.pad(p[:-1],((1,0),(0,0)));result=np.sum(p*(1-prev),axis=0);result[0]=0
    return result

def exact_path_mass(logp,path):
    x=np.asarray(logp,dtype=np.float64);y=tuple(path)
    if x.ndim!=2 or x.shape[1]<2 or not len(x) or not np.isfinite(x).all() or any(type(v)not in (int,np.int32,np.int64)or not 0<v<x.shape[1] for v in y):raise ValueError('invalid input')
    p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    labels=np.zeros(2*len(y)+1,dtype=int);labels[1::2]=y;d=np.zeros(len(labels));d[0]=1
    for row in p:
        nxt=d.copy();nxt[1:]+=d[:-1]
        if len(labels)>2:nxt[2:]+=d[:-2]*((labels[2:]!=0)&(labels[2:]!=labels[:-2]))
        d=nxt*row[labels]
    return float(d[-1]+(d[-2] if len(y)else 0.))

def partition_mass(logp,paths):
    paths=tuple(map(tuple,paths))
    if len(set(paths))!=len(paths) or not paths:raise ValueError('distinct exact paths required')
    masses=np.array([exact_path_mass(logp,q)for q in paths]);total=masses.sum()
    if total>1+1e-10:raise ValueError('not a partition')
    return np.r_[masses,max(0.,1-total)]
