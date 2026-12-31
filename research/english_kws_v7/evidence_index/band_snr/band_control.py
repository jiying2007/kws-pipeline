"""Offline paired noise intervention: preserve joint broadband SNR and body high-band SNR."""
import numpy as np
from scipy.optimize import brentq
def high_power(x,cut=2000.):
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or len(x)<8:raise ValueError('invalid body')
    w=np.hanning(len(x));a=np.fft.rfft(x*w);f=np.fft.rfftfreq(len(x),1/16000)
    p=abs(a)**2;p[1:-1 if len(x)%2==0 else None]*=2
    return float(p[f>=cut].sum()/(len(x)*np.sum(w*w)))
def body_power(x,spans):
    return float(np.mean([high_power(v[a:b])for v,(a,b)in zip(x,spans)]))
def shared_body_power(noise,spans):
    return float(np.mean([high_power(noise[a:b])for a,b in spans]))
def pair_broad(x,sl):
    return float(np.mean(np.stack(x)[:,sl]**2))
def db(x,y):
    if x<=0 or y<=0:raise ValueError('nonpositive power')
    return float(10*np.log10(x/y))
def make_noise(x,spans,sl,seed,levels):
    if len(x)!=2 or len(spans)!=2 or len(x[0])!=len(x[1]):raise ValueError('pair shape')
    N=len(x[0]);rng=np.random.default_rng(np.random.SeedSequence(seed));w=rng.normal(size=N)
    f=np.fft.rfftfreq(N,1/16000);mask=np.clip((f-1200)/600,0,1);mask=.5-.5*np.cos(np.pi*mask)
    hi=np.fft.irfft(np.fft.rfft(w)*mask,n=N);lo=w-hi
    V=pair_broad(x,sl)*10**(-.5);S=body_power(x,spans)
    # Broad power including cross term is recomputed, not approximated as additive.
    A=float(np.mean(lo[sl]**2));B=float(np.mean(lo[sl]*hi[sl]));C=float(np.mean(hi[sl]**2))
    P=shared_body_power(lo,spans);Q=(shared_body_power(lo+hi,spans)-P-shared_body_power(hi,spans))/2;U=shared_body_power(hi,spans)
    def shape(r):
        a=np.sqrt(V/(A+2*B*r+C*r*r));return a*(lo+r*hi)
    def power(r):return V*(P+2*Q*r+U*r*r)/(A+2*B*r+C*r*r)
    out={'white5':shape(1.)};ratios={}
    for level in levels:
        target=S*10**(-level/10);grid=np.r_[0.,np.logspace(-9,5,450)]
        brackets=[(a,b)for a,b in zip(grid[:-1],grid[1:])if (power(a)-target)*(power(b)-target)<=0]
        if not brackets:raise ValueError(f'band target infeasible S={S} target={target} floor={power(0)}')
        rr=[brentq(lambda r:power(r)-target,a,b,xtol=1e-13)for a,b in brackets];r=min(rr,key=lambda v:abs(np.log(max(v,1e-20))))
        k='protected0'if level==0 else 'protected_m5';out[k]=shape(r);ratios[k]=float(r)
        if abs(db(S,shared_body_power(out[k],spans))-level)>1e-6 or abs(db(pair_broad(x,sl),np.mean(out[k][sl]**2))-5)>1e-6:raise ValueError('spectral solve drift')
    if 0 in levels:out['white_match0']=out['white5']*np.sqrt(S/shared_body_power(out['white5'],spans))
    return out,ratios
def metrics(x,y,spans,sl):
    # Measured post-quantization paired noise; report joint mean and per-role band SNR.
    ds=[b.astype(float)-a.astype(float)for a,b in zip(x,y)]
    a=[v.astype(float)for v in x]
    broad=pair_broad(a,sl);noise=pair_broad(ds,sl)
    sb=body_power(a,spans);nb=body_power(ds,spans)
    return dict(broad_db=db(broad,noise),high_body_db=db(sb,nb),role_high_db=[db(high_power(v[l:h]),high_power(d[l:h]))for v,d,(l,h)in zip(a,ds,spans)],role_body_broad_db=[db(np.mean(v[l:h]**2),np.mean(d[l:h]**2))for v,d,(l,h)in zip(a,ds,spans)])
