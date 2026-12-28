"""Causally available segment-score distillation at a fixed margin scale."""
import numpy as np
from word_embedding_loss import normalize,normalize_backward

def margin_targets(distance,teacher_cut,student_cut):
    d=np.asarray(distance,float)
    if not np.isfinite(d).all() or np.any((d<0)|(d>2)) or not 0<teacher_cut<2 or not 0<student_cut<2:raise ValueError('invalid teacher distance')
    return np.clip(d*(student_cut/teacher_cut),0,2)

def distance_distill(z,pairs,targets,labels,delta=.1):
    z=np.asarray(z,float);pairs=np.asarray(pairs,int);t=np.asarray(targets,float);y=np.asarray(labels,float)
    if z.ndim!=2 or not np.isfinite(z).all() or pairs.ndim!=2 or pairs.shape[1]!=2 or not len(pairs) or len(t)!=len(pairs) or len(y)!=len(pairs) or np.any(pairs<0) or np.any(pairs>=len(z)) or not np.isfinite(t).all() or np.any((t<0)|(t>2)) or not np.isin(y,[0.,1.]).all() or delta<=0:raise ValueError('invalid score target')
    e,n=normalize(z);a,b=pairs.T;d=1-np.sum(e[a]*e[b],axis=1);r=d-t
    w=np.array([.5/max(1,np.sum(y==k)) for k in y]);u=np.abs(r);loss=np.sum(w*np.where(u<delta,.5*r*r/delta,u-.5*delta))
    g=-w*np.clip(r/delta,-1,1);h=np.zeros_like(e);np.add.at(h,a,g[:,None]*e[b]);np.add.at(h,b,g[:,None]*e[a])
    return float(loss),normalize_backward(e,n,h)

def physical_window(pcm,t,end,age,history=3200):
    """Only PCM through the actual causal scanner availability, never suffix."""
    x=np.asarray(pcm);t=np.asarray(t)
    if x.ndim!=1 or x.dtype!=np.int16 or t.ndim!=1 or not 0<=age<=end<len(t) or history<0:raise ValueError('invalid interval')
    start=int(t[end-age])-880;avail=int(t[end])
    if not 0<=start<avail<=len(x):raise ValueError('physical window outside PCM')
    a=max(0,start-history);p=np.r_[np.zeros(history-(start-a),np.int16),x[a:avail]]
    return p,start,avail,history
