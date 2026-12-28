"""Local CTC peak evidence from independently recomputed visible prefixes.
Nominal teacher frame coordinates are not physical phoneme boundaries.
"""
import numpy as np

def stable_peaks(early,late,allowed,confidence=.50,tolerance=2,tail=4):
    a=np.asarray(early,float);b=np.asarray(late,float);allow=set(allowed)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1]or not len(a)or len(b)<len(a)or not np.isfinite(a).all()or not np.isfinite(b).all()or not 0<confidence<1 or tolerance<0 or tail<0 or 0 in allow:raise ValueError('invalid peak evidence')
    def peaks(x):
        p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True);g=p.argmax(1);res=[]
        i=0
        while i<len(g):
            j=i+1
            while j<len(g)and g[j]==g[i]:j+=1
            k=i+int(np.argmax(p[i:j,g[i]]));c=int(g[i])
            if c in allow and p[k,c]>=confidence:res.append((k,c,float(p[k,c])))
            i=j
        return res
    A=[r for r in peaks(a)if r[0]<len(a)-tail];B=[r for r in peaks(b)if r[0]<len(a)-tail+tolerance];out=[];last=-1
    # monotone one-to-one matching, no repeated token instance reused.
    for x,c,p in A:
        cand=[(abs(y-x),y,v)for y,d,v in B if d==c and y>last and abs(y-x)<=tolerance]
        if not cand:continue
        _,y,v=min(cand);out.append((x,y,c,min(p,v)));last=y
    return out

def band(teacher_index,available_samples,student_ticks,nominal_offset=720,hop=320,past=1,future=3):
    """Student complete-frame band with fixed nominal teacher grid, bounded by actual prefix.
    Teacher output is noncausal; this is a training loss support, not a causal teacher time claim.
    """
    vals=(teacher_index,available_samples,student_ticks,nominal_offset,hop,past,future)
    if any(type(x) is not int for x in vals)or min(teacher_index,available_samples,student_ticks,past,future)<0 or hop<=0:raise ValueError('invalid sample contract')
    sample=nominal_offset+hop*teacher_index;center=max(0,(sample-560+319)//320);n=min(student_ticks,max(0,(available_samples-560)//320+1));lo=max(0,center-past);hi=min(n,center+future+1)
    return (lo,hi) if hi>lo else None
