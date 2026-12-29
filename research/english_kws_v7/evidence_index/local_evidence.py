"""Occurrence-conditioned shared-vowel anchor and causal multi-cue evidence.
The alignment is only a query-local coordinate hypothesis, not pronunciation truth.
"""
import numpy as np
from ctc_path_contrast import exact_states

def shared_anchor(lp,full,deleted,boundary=3):
    a,b=tuple(full),tuple(deleted)
    i=next((i for i,(x,y) in enumerate(zip(a,b))if x!=y),None)
    if i is None or len(a)!=len(b)+1 or a[:i]+a[i+1:]!=b or i>=len(b):
        raise ValueError('exact single deletion before shared suffix required')
    records=[]
    for q,j in ((a,i+1),(b,i)):
        best=None
        for path,ix in ((q,j),((boundary,)+q,j+1)):
            score,occ=exact_states(lp,path)
            if occ is None:continue
            v=occ[:,2*ix+1];c=np.cumsum(v)/v.sum();frame=int(np.searchsorted(c,.5))
            if best is None or score>best[0]:best=(score,frame)
        records.append(best)
    if any(x is None for x in records):return None
    a,b=records
    return dict(frame=a[1]if a[0]>b[0]else b[1],full_frame=a[1],deleted_frame=b[1],spread=abs(a[1]-b[1]),log_margin=a[0]-b[0])

def raw_cues(pcm,anchor,cut):
    """12 × 20ms cue frames around a hypothesized vowel; all reads < cut.
    Index grid origin supplied by caller, no source/word identity feature.
    """
    p=np.asarray(pcm)
    if p.ndim!=1 or p.dtype!=np.int16 or type(anchor)is not int or type(cut)is not int or not 0<cut<=len(p):
        raise ValueError('bad PCM clock')
    vals=[];freq=np.fft.rfftfreq(320,1/16000)
    bands=((0,300),(300,800),(800,1500),(1500,3000),(3000,5000),(5000,8000))
    for d in range(-160,80,20):
        e=anchor+16*d; idx=np.arange(e-320,e);ok=(idx>=0)&(idx<cut);x=np.zeros(320);x[ok]=p[idx[ok]].astype(np.float64)/32768
        x=x-x.mean();power=np.abs(np.fft.rfft(x*np.hanning(320)))**2;total=float(power.sum());eps=1e-12
        rel=[np.log((float(power[(freq>=lo)&(freq<hi)].sum())+eps)/(total+eps))for lo,hi in bands]
        rms=float(np.sqrt(np.mean(x*x)));cent=float(freq@power/(total+eps))/8000
        ac=max((float(x[:-k]@x[k:])/(np.linalg.norm(x[:-k])*np.linalg.norm(x[k:])+eps)for k in range(40,201,8)),default=0)
        zcr=float(np.mean(x[1:]*x[:-1]<0));vals.append([*rel,np.log(rms+1e-6),cent,ac,zcr,float(ok.mean())])
    a=np.array(vals,np.float32);a[:,6]-=a[:,6].max()
    return a.reshape(-1)

def local_posterior(lp,anchor,vtoken):
    p=np.asarray(lp,np.float64)
    if p.ndim!=2 or not 0<vtoken<p.shape[1]:raise ValueError('invalid posterior')
    a=np.exp(p-np.logaddexp.reduce(p,axis=1,keepdims=True));v=[]
    for off in range(-8,4):
        t=anchor['frame']+off
        if 0<=t<len(a):v.extend([a[t,vtoken],a[t,0],float(a[t].max()),1.])
        else:v.extend([0.,0.,0.,0.])
    return np.array(v+[min(anchor['spread'],12)/12,np.tanh(anchor['log_margin']/8)],np.float32)
