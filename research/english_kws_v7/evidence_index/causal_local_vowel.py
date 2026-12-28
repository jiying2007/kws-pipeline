"""Causal 65 ms local spectral features and event decoding, research only."""
import numpy as np
from numpy_pcm_fbank import mel80

def frame_features(pcm):
    x=np.asarray(pcm)
    if x.ndim!=1 or x.dtype!=np.int16:raise ValueError('PCM16 required')
    if len(x)<400:return np.zeros((0,20)),np.zeros(0),np.zeros(0)
    m=mel80(x).astype(float).reshape(-1,20,4).mean(2);m-=m.mean(1,keepdims=True)
    q=np.lib.stride_tricks.sliding_window_view(x,400)[::160].astype(float)/32768
    e=np.mean(q*q,axis=1);corr=np.fft.irfft(abs(np.fft.rfft(q,n=1024,axis=1))**2,n=1024,axis=1)[:,40:161]
    per=corr.max(1)/(e*400+1e-16)
    return m,np.sqrt(e),per

def causal_windows(m,rms,period,adapt=False):
    m=np.asarray(m,dtype=float);rms=np.asarray(rms);period=np.asarray(period)
    if m.ndim!=2 or m.shape[1]!=20 or rms.shape!=(len(m),)or period.shape!=(len(m),):raise ValueError('invalid frame features')
    # Past-only running mean of active frames, current frame excluded. No fit on held data.
    a=m.copy();state=np.zeros(20);valid=False;quiet=0
    if adapt:
        for i,row in enumerate(m):
            voiced=rms[i]>=.006 and period[i]>=.35
            if valid:a[i]=row-state
            if voiced:
                if not valid:state=row.copy();valid=True
                else:state=.98*state+.02*row
                quiet=0
            else:
                quiet+=1
                if quiet>=50:valid=False;state.fill(0)
    if len(m)<5:return np.zeros((0,100)),np.zeros((0,20)),np.zeros(0,dtype=bool),np.zeros(0,dtype=int)
    # Sliding window index maps to the final past frame, timestamp is its completion (not center).
    f=np.lib.stride_tricks.sliding_window_view(a,5,axis=0).transpose(0,2,1)
    v=(rms>=.006)&(period>=.35);gate=np.lib.stride_tricks.sliding_window_view(v,5).sum(1)>=3
    t=np.arange(4,len(m))*160+400
    return f.reshape(-1,100),f.mean(1),gate,t

def weighted_ridge(x,y,classes=3):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=int)
    if x.ndim!=2 or y.shape!=(len(x),)or set(y.tolist())!=set(range(classes))or not np.isfinite(x).all():raise ValueError('all classes required')
    weights=np.array([len(y)/(classes*np.count_nonzero(y==c))for c in y]);mu=np.average(x,axis=0,weights=weights);sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=weights)),1e-3);z=(x-mu)/sd
    t=np.eye(classes)[y];z=np.c_[z,np.ones(len(z))];reg=np.eye(z.shape[1]);reg[-1,-1]=0
    w=np.linalg.solve((z.T*weights)@z+reg,(z.T*weights)@t)
    return w,mu,sd

def ridge_scores(x,model):
    w,mu,sd=model;z=(np.asarray(x,dtype=float)-mu)/sd;return np.c_[z,np.ones(len(z))]@w

def decisions(scores,gate,minimum=.5,margin=.1):
    s=np.asarray(scores);g=np.asarray(gate,dtype=bool)
    if s.ndim!=2 or s.shape[1]!=3 or g.shape!=(len(s),)or not np.isfinite(s).all():raise ValueError('invalid scores')
    o=np.argsort(s,axis=1);a=o[:,-1];b=o[:,-2];r=np.arange(len(s));return np.where(g&(a<2)&(s[r,a]>=minimum)&(s[r,a]-s[r,b]>=margin),a,-1)

def decode_events(roles,times,persistence=3,rearm=3):
    """Edge-triggered per role; require rearm nonmatching frames, no future."""
    rr=np.asarray(roles);tt=np.asarray(times)
    if rr.shape!=tt.shape or persistence<1 or rearm<1 or np.any(np.diff(tt)<=0):raise ValueError('invalid event inputs')
    events=[];run=[0,0];off=[rearm,rearm];armed=[True,True]
    for role,t in zip(rr,tt):
        for c in (0,1):
            if role==c:
                off[c]=0;run[c]+=1
                if armed[c] and run[c]>=persistence:events.append((int(t),c));armed[c]=False
            else:
                run[c]=0;off[c]+=1
                if off[c]>=rearm:armed[c]=True
    return events
