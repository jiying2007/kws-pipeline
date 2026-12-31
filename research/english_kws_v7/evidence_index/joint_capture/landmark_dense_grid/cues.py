"""Causal release grid; clean waveform heuristics are offline labels, not runtime inputs."""
import numpy as np
SR=16000;WINDOW=1920;HOP=320
BANDS=(0,300,700,1400,2500,4000,6000,8001)
def frames(x):
    # 20ms non-overlapping blocks, with no future padding.
    a=np.asarray(x,dtype=np.float64).reshape(-1,320)
    spec=abs(np.fft.rfft(a*np.hanning(320),axis=1))**2
    f=np.fft.rfftfreq(320,1/SR)
    energy=np.stack([spec[:,(f>=l)&(f<h)].sum(1)for l,h in zip(BANDS,BANDS[1:])],1)
    rms=np.sqrt((a*a).mean(1)+1e-10)
    periodic=np.array([max(np.dot(y[:-lag],y[lag:])/(np.sqrt(np.dot(y[:-lag],y[:-lag])*np.dot(y[lag:],y[lag:]))+1e-9)for lag in range(40,201,8))for y in a])
    return energy,rms,periodic
def features(x,hop=HOP):
    x=np.asarray(x,dtype=np.float64);n=len(x)//320;E,R,P=frames(x[:n*320])
    pos=np.arange(WINDOW,len(x)+1,hop,dtype=int)
    assert hop%320==0
    cum=np.cumsum(x*x);rms=np.sqrt(cum[pos-1]/pos).clip(1e-4,None)
    indices=pos[:,None]//320-np.arange(6,0,-1)[None,:]
    # Both total level relative to prefix and band shape; not normalized with future samples.
    reg=np.log((E[indices]+1e-9)/(E[indices].sum(-1,keepdims=True)+1e-8))
    lev=np.log((R[indices]+1e-6)/rms[:,None])
    F=np.concatenate([reg,lev[:,:,None],P[indices][:,:,None]],2).reshape(len(pos),-1)
    return pos,F.astype(np.float32)
def anchors(x,nominal):
    """Fixed clean-only cue proposal near an offline nominal mark; no truth claim.
    Report multiple candidates/absence; common measurements independent of role."""
    n=len(x)//320;E,R,P=frames(np.array(x[:n*320],float));c=160+320*np.arange(n)
    hi=E[:,4:].sum(1);total=E.sum(1)
    db=10*np.log10(total+1e-10);hf=10*np.log10(hi+1e-10)
    # Use the same search interval for B and V. No global role-conditioned window.
    ix=np.where(abs(c-nominal)<=1600)[0];ix=ix[(ix>=2)&(ix<n-2)]
    if len(ix)==0:return dict(closure=None,release=None,frication=None,transition=None)
    # Closure candidate: minimum high-band-energy two-frame average.
    closure=int(ix[np.argmin((hf[ix-1]+hf[ix])/2)])
    # Release evidence: broadband increase after low-energy candidate, not assumed mandatory.
    after=ix[ix>closure]
    burst=int(after[np.argmax(db[after]-db[after-1])]) if len(after) else None
    rel=None if burst is None or db[burst]-db[burst-1]<4 else int(c[burst])
    # Sustained high-band evidence, not just relative ratio in silence.
    fscore=(hf[ix-1]+hf[ix]+hf[ix+1])/3
    fr=int(ix[np.argmax(fscore)])
    fric=int(c[fr]) if fscore.max()-np.median(hf[ix])>=1 else None
    # Vowel-transition proxy: rise in periodic energy after nominal.
    a=ix[ix>=np.searchsorted(c,nominal)];tr=int(a[np.argmax(P[a]*np.sqrt(total[a]))]) if len(a) else None
    return dict(closure=int(c[closure]),release=rel,frication=fric,transition=None if tr is None else int(c[tr]))
def labels(pos,span,anchor,role,clean_rms,arm):
    c=pos-960
    mid=int(sum(span)/2)
    if arm=='wave':
        candidate=anchor['frication'] if role==0 else anchor['release']
        # Ambiguous/missing evidence retains nominal label but lower weight, no exclusion.
        if candidate is not None:mid=int(candidate)
    # Evaluation never uses these arm-specific labels; only train.
    delta=abs(c-mid);y=np.full(len(c),2,dtype=int)
    y[clean_rms<.001]=3
    y[delta<=480]=role
    w=np.ones(len(c));w[(delta>480)&(delta<=1280)]=0
    if arm=='wave' and candidate is None:w[delta<=480]*=.5
    return y,w
