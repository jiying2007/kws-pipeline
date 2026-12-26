"""Matched fixed-window CTC deletion diagnostic; not a pronunciation admission rule."""
import numpy as np
from numpy_native_trainability import ctc_loss_gradient,logsoftmax

def deletion_margin(logits,paths,index):
    """Compare equal-prior unique canonical paths vs delete one reference phone.
    Always use the same frame interval; no score per reference length normalization.
    """
    p=logsoftmax(np.asarray(logits,dtype=float))
    paths=sorted(set(tuple(x) for x in paths))
    if not paths or not all(-len(x)<=index<len(x) and len(x)>1 for x in paths):raise ValueError('invalid paths/index')
    pos=[index%len(x) for x in paths]
    removed=sorted(set(x[:i]+x[i+1:] for x,i in zip(paths,pos)))
    if set(paths)&set(removed):raise ValueError('overlapping diagnostics')
    def mass(y):
        a=np.array([-ctc_loss_gradient(p,x)[0] for x in y]);return float(np.logaddexp.reduce(a)-np.log(len(a)))
    a,b=mass(paths),mass(removed)
    return a-b,a,b

def pcm_tail_features(pcm,sr=16000):
    """Nonlabel acoustic measurements, independent of observer logits.
    25 ms Hann windows, 10 ms step. Report voicing and harmonic band ratios,
    not physiological classification of schwa or syllabic nasal.
    """
    x=np.asarray(pcm,dtype=float)/32768
    if sr!=16000 or x.ndim!=1 or len(x)<400 or not np.isfinite(x).all():raise ValueError('invalid mono PCM')
    frames=np.lib.stride_tricks.sliding_window_view(x,400)[::160];window=np.hanning(400)
    energy=np.maximum(np.mean(frames**2,axis=1),1e-16);active=np.where(energy>=max(1e-8,energy.max()*1e-4))[0]
    if not len(active):raise ValueError('no active waveform')
    end=int(active[-1]);start=max(0,end-59);f=frames[start:end+1];f=f-f.mean(1,keepdims=True)
    power=abs(np.fft.rfft(f*window,n=512))**2;freq=np.fft.rfftfreq(512,1/sr)
    def band(lo,hi):return power[:,(freq>=lo)&(freq<hi)].sum(1)
    low=band(100,500);mid=band(500,2500);high=band(2500,7000)
    denom=np.sum(f*f,axis=1)+1e-16
    periodic=np.max(np.stack([(f[:,lag:]*f[:,:-lag]).sum(1)/denom for lag in range(40,161)],1),axis=1)
    return {'start_frame':start,'end_frame':end,'rms_db':10*np.log10(energy[start:end+1]),'periodicity':periodic,'mid_low_db':10*np.log10((mid+1e-12)/(low+1e-12)),'high_low_db':10*np.log10((high+1e-12)/(low+1e-12))}
