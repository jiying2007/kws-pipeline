"""Research-only fixed local spectral probe; not a streaming endpoint or phonetic truth.
Uses an utterance-level candidate interval; held sources must remain outside fitting.
"""
import numpy as np
from numpy_pcm_fbank import mel80

def features(pcm):
    x=np.asarray(pcm,dtype=float)/32768.
    if x.ndim!=1 or len(x)<400 or not np.isfinite(x).all():raise ValueError('invalid mono PCM')
    f=np.lib.stride_tricks.sliding_window_view(x,400)[::160];e=np.mean(f*f,axis=1);active=np.where(e>=max(1e-8,e.max()*1e-4))[0]
    if not len(active):return None
    a,b=int(active[0]),int(active[-1]);lo=a+int((b-a)*.2);hi=a+int((b-a)*.8)
    period=np.max(np.stack([(f[:,lag:]*f[:,:-lag]).sum(1)/(np.sum(f*f,axis=1)+1e-16)for lag in range(40,161)],1),axis=1);scores=np.maximum(period,0)*np.sqrt(e);starts=np.arange(lo,hi-3)
    if not len(starts):return None
    start=int(starts[np.argmax([sum(scores[j:j+5])for j in starts])]);m=mel80(np.asarray(pcm))[start:start+5].astype(float).reshape(5,20,4).mean(2);m-=m.mean(1,keepdims=True)
    return dict(duration=np.array([(b-a)*.01]),pooled=m.mean(0),ordered=m.ravel(),interval=[start,start+5])

def ridge_fit(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if x.ndim!=2 or y.shape!=(len(x),)or set(y.tolist())!={-1.,1.}or not np.isfinite(x).all():raise ValueError('invalid training rows')
    mu=x.mean(0);scale=np.maximum(x.std(0),1e-3);a=(x-mu)/scale;w=np.linalg.solve(a.T@a+np.eye(x.shape[1]),a.T@y)
    return w,mu,scale

def predict(x,model):
    w,mu,scale=model;return (np.asarray(x,dtype=float)-mu)/scale@w
