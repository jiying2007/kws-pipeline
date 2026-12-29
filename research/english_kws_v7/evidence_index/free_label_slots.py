"""Teacher-defined timing slots, not phonetic truth or a deployable detector."""
import numpy as np

def project(logp):
    a=np.asarray(logp,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=43 or not len(a) or not np.isfinite(a).all(): raise ValueError("invalid posterior")
    a=a-np.logaddexp.reduce(a,axis=1,keepdims=True)
    return np.concatenate([a[:,:40],np.logaddexp.reduce(a[:,40:],axis=1,keepdims=True)],axis=1)

def slots(teacher,expected,student_frames,cut,radius=2,min_conf=.5):
    """Exact unforced greedy transcript required, then disjoint peak-centered support.
    HuBERT nominal availability 400+320t; student availability 560+320t.
    Offline teacher context restricted to the declared PCM cut, not each slot."""
    t=project(teacher); x=t.argmax(1); runs=[]
    for i,k in enumerate(x):
        if not i or k!=x[i-1]: runs.append([int(k),i,i+1])
        else: runs[-1][2]=i+1
    runs=[(k,a,b) for k,a,b in runs if k]
    if [k for k,a,b in runs]!=list(expected): return None
    if student_frames<1 or 560+320*(student_frames-1)>cut or 400+320*(len(t)-1)>cut: raise ValueError("clock exceeds cut")
    peaks=[a+int(np.argmax(t[a:b,k])) for k,a,b in runs]
    if any(np.exp(t[p,k])<min_conf for (k,a,b),p in zip(runs,peaks)): return None
    out=[]
    for i,((k,a,b),p) in enumerate(zip(runs,peaks)):
        # Midpoint between teacher peaks in sample coordinates, converted to student available ticks.
        center=400+320*p
        low=max(0,center-radius*320)
        high=min(cut,center+radius*320+160)
        if i: low=max(low,(400+320*peaks[i-1]+center)//2+1)
        if i+1<len(peaks): high=min(high,(center+400+320*peaks[i+1])//2)
        ix=np.flatnonzero((560+320*np.arange(student_frames)>=low)&(560+320*np.arange(student_frames)<=high))
        if not len(ix): return None
        out.append((k,int(ix[0]),int(ix[-1])+1,p))
    return out

def ranks(student,regions):
    a=project(student);result=[]
    for k,lo,hi,p in regions:
        if not 0<=lo<hi<=len(a) or not 1<=k<=39: raise ValueError("invalid region")
        maxes=a[lo:hi].max(0)
        # Competition over all classes, including blank and OTHER; no target-only search.
        rank=int(1+np.count_nonzero(maxes>=maxes[k])-1)
        nonblank=int(1+np.count_nonzero(maxes[1:]>=maxes[k])-1)
        result.append(dict(phone=k,lo=lo,hi=hi,teacher_peak=p,rank=rank,nonblank_rank=nonblank,winner=int(maxes.argmax()),nonblank_winner=int(1+maxes[1:].argmax()),score=float(maxes[k])))
    return result
