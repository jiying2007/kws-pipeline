"""Matched, causal completed-interval metric objective (ordinary speech)."""
import numpy as np
from word_embedding_loss import normalize, normalize_backward

def pair_loss(z, pairs, labels, cutoff, scale=12.):
    z=np.asarray(z,float); pairs=np.asarray(pairs,int); labels=np.asarray(labels,float)
    if z.ndim!=2 or pairs.ndim!=2 or pairs.shape[1]!=2 or len(pairs)!=len(labels) or not len(pairs) or not np.isfinite(z).all() or not np.isin(labels,[0.,1.]).all() or np.any(pairs<0) or np.any(pairs>=len(z)) or not 0<cutoff<2 or scale<=0: raise ValueError('invalid pair objective')
    e,n=normalize(z); a,b=pairs.T
    s=scale*(np.sum(e[a]*e[b],axis=1)-1+cutoff)
    # Balanced groups, not a closed-set softmax. Unknowns need not cluster.
    weights=np.array([.5/max(1,np.sum(labels==v)) for v in labels])
    loss=np.sum(weights*(np.logaddexp(0,s)-labels*s))
    d=weights*scale*(np.exp(-np.logaddexp(0,-s))-labels)
    g=np.zeros_like(e)
    np.add.at(g,a,d[:,None]*e[b]); np.add.at(g,b,d[:,None]*e[a])
    return float(loss),normalize_backward(e,n,g)

def negative_pairs(scores,mask,seed):
    """One hardest and one age-matched random interval per query/segment."""
    s=np.asarray(scores,float);mask=np.asarray(mask,bool)
    if s.ndim!=3 or mask.shape!=s.shape[:2]:raise ValueError('bad mask')
    rng=np.random.default_rng(seed); hard=[];control=[]
    for r in range(s.shape[2]):
        valid=mask & np.isfinite(s[:,:,r])
        if not valid.any():continue
        i,j=np.unravel_index(np.argmin(np.where(valid,s[:,:,r],np.inf)),valid.shape)
        c=np.flatnonzero(valid[:,j]); others=c[c!=i]
        k=int(rng.choice(others if len(others) else c))
        hard.append((int(i),int(j),r));control.append((k,int(j),r))
    return hard,control
