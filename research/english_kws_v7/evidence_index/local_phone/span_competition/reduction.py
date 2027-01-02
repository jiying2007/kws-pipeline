"""Disjoint spatial regions, shared score cube. All comparisons strict."""
import numpy as np
def peak(v, mask, cols):
    if not mask.any() or len(cols)==0:return None
    ix=np.flatnonzero(mask);cols=np.asarray(cols,int)
    rows, q=np.unravel_index(np.argmax(v[np.ix_(ix,cols)]),(len(ix),len(cols)))
    return (float(v[ix[rows],cols[q]]),int(ix[rows]),int(cols[q]))
def reduce(v, near):
    if v.ndim!=2 or v.shape[1]<2 or len(v)!=len(near):raise ValueError("shape")
    all_=np.ones(len(v),bool);target=peak(v,all_,[0]);tn=peak(v,near,[0]);to=peak(v,~near,[0])
    out=dict(target=target,near_target=tn,off_target=to,global_comp=peak(v,all_,np.arange(1,v.shape[1])))
    if tn is None:return out
    same=np.arange(len(v))==tn[1]
    for typ,cols in [('all',np.arange(1,v.shape[1])),('sibling',[1]),('absent',np.arange(2,v.shape[1]))]:
        for part,mask in [('same',same),('near',near),('off',~near)]:
            out[typ+'_'+part]=peak(v,mask,cols)
    return out
def win(a,b):return b is None or (a is not None and a[0]>b[0])
