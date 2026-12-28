"""Position-specific forced CTC alignment, research diagnostic only.
A forced path does not prove the intended phone was acoustically present.
"""
import numpy as np
from numpy_native_trainability import logsoftmax

def viterbi_positions(logits,path):
    p=logsoftmax(np.asarray(logits,dtype=float));y=np.asarray(path,dtype=int)
    if p.ndim!=2 or y.ndim!=1 or len(y)==0 or np.any(y<=0)or np.any(y>=p.shape[1])or not np.isfinite(p).all():raise ValueError('invalid CTC input')
    T,C=p.shape;lab=np.zeros(2*len(y)+1,dtype=int);lab[1::2]=y;S=len(lab);a=np.full((T,S),-np.inf);back=np.full((T,S),-1,dtype=np.int32);a[0,:2]=p[0,lab[:2]]
    for t in range(1,T):
        for j in range(S):
            choices=[j]
            if j>0:choices.append(j-1)
            if j>1 and lab[j]!=0 and lab[j]!=lab[j-2]:choices.append(j-2)
            k=max(choices,key=lambda k:(a[t-1,k],-k));a[t,j]=a[t-1,k]+p[t,lab[j]];back[t,j]=k
    last=max((S-1,S-2),key=lambda j:a[-1,j]);val=float(a[-1,last])
    if not np.isfinite(val):raise ValueError('unreachable CTC path')
    states=np.empty(T,dtype=int);states[-1]=last
    for t in range(T-1,0,-1):states[t-1]=back[t,states[t]]
    out=[]
    for i,ph in enumerate(y):
        ix=np.where(states==2*i+1)[0]
        if not len(ix):raise RuntimeError('invalid missing forced state')
        out.append(dict(position=i,phone=int(ph),start=int(ix[0]),end=int(ix[-1])+1))
    return dict(score=val,positions=out,states=states)

def neutral_onset_interval(a,b,hop,position_a,position_b,maximum_disagreement_samples):
    """Same two candidate roles allowed on every clip, independent of intended role."""
    x=a['positions'][position_a];y=b['positions'][position_b]
    c1=(x['start']+x['end'])*hop//2;c2=(y['start']+y['end'])*hop//2
    return dict(midpoint=(c1+c2)//2,disagreement=abs(c1-c2),resolved=abs(c1-c2)<=maximum_disagreement_samples)
