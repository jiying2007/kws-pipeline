"""Matched hard-negative samples from actual causal emitted event excursions."""
import numpy as np

def select_matched_negatives(scores,eligible,events,max_per_stream=4):
    z=np.asarray(scores,float);mask=np.asarray(eligible)
    if z.ndim!=3 or z.shape!=mask.shape or mask.dtype!=np.bool_ or np.isnan(z).any()or np.isposinf(z).any():
        raise ValueError('invalid score lattice or mask')
    if type(max_per_stream)is not int or max_per_stream<1:raise ValueError('budget')
    positive=mask & np.isfinite(z) & (z>0)
    on=np.any(positive,axis=(1,2));cluster=np.cumsum(on & ~np.r_[False,on[:-1]])-1
    reps={};last=-1
    for start,end,role,score in events:
        if any(type(x) not in (int,np.int64,np.int32)for x in (start,end,role)):raise ValueError('event indices')
        age=end-start
        if not 0<=start<=end<z.shape[0] or not 0<=age<z.shape[1] or not 0<=role<z.shape[2] or start<=last:
            raise ValueError('invalid non-overlapping emitted interval')
        last=end
        if not np.isclose(float(score),z[end,age,role],atol=1e-10,rtol=1e-10) or not score>0:
            raise ValueError('emission score mismatch')
        if not positive[end,age,role]:continue
        k=int(cluster[end]);ix=(int(end),int(age),int(role));v=float(z[ix])
        if k not in reps or v>reps[k][0]:reps[k]=(v,ix)
    chosen=sorted(reps.values(),key=lambda r:(-r[0],r[1]))[:max_per_stream]
    grouped=[i for _,i in chosen];K=len(grouped)
    allidx=[tuple(map(int,i))for i in np.argwhere(positive)]
    top=sorted(allidx,key=lambda i:(-z[i],i))[:K]
    return dict(event=grouped,top=top,clusters=len(reps),positive_windows=len(allidx),budget=K)

def frozen_negative_loss(scores,indices):
    z=np.asarray(scores,float);g=np.zeros_like(z)
    if not indices:return 0.,g
    if len(set(map(tuple,indices)))!=len(indices):raise ValueError('duplicate negative')
    vals=[]
    for ix in indices:
        v=float(z[ix])
        if not np.isfinite(v):raise ValueError('invalid selected score')
        vals.append(float(np.logaddexp(0,v)));g[ix]=np.exp(-np.logaddexp(0,-v))/len(indices)
    return float(np.mean(vals)),g
