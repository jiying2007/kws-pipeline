"""Exact student-window mining and teacher same-physical-window scoring.
A teacher relative score is weak evidence, never an independent timing or
pronunciation label. No window expansion for teacher verification."""
import numpy as np
from ctc_endpoint_loss import endpoint_loss_gradient

def top_windows(scores,k=1,max_iou=.5):
    a=np.asarray(scores,dtype=float)
    if a.ndim!=2 or not a.size or np.isnan(a).any() or np.isposinf(a).any() or type(k)!=int or k<1 or not 0<=max_iou<=1:raise ValueError('bad windows')
    T,W=a.shape;t=np.arange(T)[:,None];age=np.arange(W)[None,:]+1;start=t+1-age;end=t+1
    valid=np.isfinite(a)&(start>=0)
    b=np.where(valid,a,-np.inf);out=[]
    for _ in range(k):
        i,j=np.unravel_index(np.argmax(b),b.shape)
        if not np.isfinite(b[i,j]):break
        lo=int(i-j);hi=int(i+1);out.append((lo,hi,float(b[i,j])))
        overlap=np.maximum(0,np.minimum(end,hi)-np.maximum(start,lo));union=np.maximum(end,hi)-np.minimum(start,lo)
        b=np.where(overlap/np.maximum(union,1)<=max_iou,b,-np.inf)
        b[i,j]=-np.inf
    return out

def teacher_same_window(logp,query,lo,hi,student_stride=640,student_width=880,teacher_stride=320,teacher_width=400):
    """Map the student span support via teacher frame centers. No padding or
    nearest-window substitution. Return None if exact query is unreachable."""
    p=np.asarray(logp,dtype=float)
    if p.ndim!=2 or not np.isfinite(p).all() or not 0<=lo<hi or not query:raise ValueError('bad teacher window')
    a=lo*student_stride;b=(hi-1)*student_stride+student_width
    center=np.arange(len(p))*teacher_stride+(teacher_width-1)/2
    ix=np.flatnonzero((center>=a)&(center<b))
    need=len(query)+sum(x==y for x,y in zip(query,query[1:]))
    if len(ix)<need:return None
    s,e=int(ix[0]),int(ix[-1])+1
    l,_=endpoint_loss_gradient(p[s:e],query)
    return -l,s,e

def relative_negative_weights(positive,negative):
    """Fixed normalized weights with a nonzero floor; missing teacher
    evidence does not remove actual ordinary text-negative supervision."""
    a=np.array([.25 if positive is None or v is None else .25+np.clip(positive-v,0,2)for v in negative],dtype=float)
    if not len(a)or not np.isfinite(a).all():raise ValueError('bad relative weights')
    return a/a.sum()

def teacher_contained_peak(scores,lo,hi,student_stride=640,student_width=880,teacher_stride=320,teacher_width=400):
    """Max exact teacher CTC span fully within the student support, using
    teacher frame centers and age-indexed scores. Never searches outside."""
    z=np.asarray(scores,dtype=float)
    if z.ndim!=2 or np.isnan(z).any() or np.isposinf(z).any()or not 0<=lo<hi:raise ValueError('bad teacher score matrix')
    a=lo*student_stride;b=(hi-1)*student_stride+student_width
    center=np.arange(len(z))*teacher_stride+(teacher_width-1)/2
    ix=np.flatnonzero((center>=a)&(center<b))
    if not len(ix):return None
    t=np.arange(len(z))[:,None];start=t-np.arange(z.shape[1])[None,:]
    v=np.where((t<=ix[-1])&(start>=ix[0])&(start>=0),z,-np.inf)
    q,k=np.unravel_index(np.argmax(v),v.shape)
    if not np.isfinite(v[q,k]):return None
    return float(v[q,k]),int(q-k),int(q+1)
