"""Ordinary synthetic intent-only diagnostic; no target admission or detection."""
import numpy as np

def energy_span(p):
    x=np.asarray(p)
    if x.ndim!=1 or len(x)<640 or not np.isfinite(x).all():raise ValueError('bad PCM')
    n=len(x)//160
    rms=np.sqrt(np.mean(x[:n*160].astype(float).reshape(n,160)**2,axis=1))
    active=rms>=max(32,float(rms.max())*.0316227766)
    support=np.convolve(active.astype(int),np.ones(3,int),mode='same')>=2
    i=np.flatnonzero(active&support)
    if not len(i):raise ValueError('no independent energy support')
    a,b=int(i[0])*160,(int(i[-1])+1)*160
    if b-a<640:raise ValueError('very short energy span')
    return a,b

def edge_span(span,initial,width=2400):
    a,b=span
    if not 0<=a<b or width<640:raise ValueError('bad span')
    w=min(width,b-a)
    return (a,a+w) if initial else (b-w,b)

def edge_features(pcm,a,b):
    p=np.asarray(pcm)
    if p.ndim!=1 or not 0<=a<b<=len(p) or b-a<400 or not np.isfinite(p[a:b]).all():raise ValueError('bad edge')
    x=p[a:b].astype(float)/32768
    frames=np.stack([x[k:k+400]for k in range(0,len(x)-399,160)])
    power=abs(np.fft.rfft(frames*np.hanning(400)))**2
    f=np.fft.rfftfreq(400,1/16000)
    bands=[np.log((power[:,(f>=lo)&(f<hi)].sum(1)+1e-6)/(power.sum(1)+1e-5))
           for lo,hi in zip([0,200,400,800,1200,2000,3000,4500,6000],[200,400,800,1200,2000,3000,4500,6000,8100])]
    period=[]
    for fr in frames:
        fr=fr-fr.mean();ac=np.correlate(fr,fr,'full')[399:]
        period.append(max(ac[40:201])/max(ac[0],1e-9))
    rms=np.log(np.sqrt(np.mean(frames*frames,axis=1))+1e-5)
    F=np.c_[np.stack(bands,axis=1),period,rms-rms.max()]
    return np.concatenate([z.mean(0)if len(z)else F[-1]for z in np.array_split(F,3)])

def fit_probe(X,y):
    X=np.asarray(X,float);y=np.asarray(y,float)
    if X.ndim!=2 or y.shape!=(len(X),)or set(y)!=set([-1,1])or not np.isfinite(X).all():raise ValueError('bad proxy dataset')
    mu=X.mean(0);sd=np.maximum(X.std(0),1e-4)
    A=np.c_[(X-mu)/sd,np.ones(len(X))];reg=np.eye(A.shape[1])*2.;reg[-1,-1]=1e-8
    W=np.linalg.solve(A.T@A+reg,A.T@y)
    return mu,sd,W
