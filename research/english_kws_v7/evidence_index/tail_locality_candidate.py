"""Observer-free diagnostic of post-frication acoustic tails.
Not a phoneme boundary detector or a validated pronunciation labeler.
"""
import numpy as np

def tail_features(pcm, sr=16000):
    x=np.asarray(pcm,dtype=np.float64)
    if x.ndim!=1 or sr!=16000 or len(x)<320 or not np.isfinite(x).all():
        raise ValueError("expected finite mono 16k PCM")
    frames=np.lib.stride_tricks.sliding_window_view(x,320)[::80]
    w=np.hanning(320)
    power=np.abs(np.fft.rfft(frames*w,n=512))**2
    f=np.fft.rfftfreq(512,1/sr)
    def band(lo,hi):return power[:,(f>=lo)&(f<hi)].sum(1)
    total=band(80,7900); peak=float(total.max())
    if peak<=0:return None
    active=total>peak*10**(-3.5)
    idx=np.flatnonzero(active)
    if len(idx)<8:return None
    # Separate speech islands at >=60 ms inactive frame extent.
    # Select earliest island that can contain sufficient frication/tail,
    # using no future island's end for anchor location.
    islands=np.split(idx,np.flatnonzero(np.diff(idx)>12)+1)
    # A qualified island must contain the frication and tail itself; no
    # continuation across an inactive gap. Return first such island.
    for island in islands:
        if len(island)<8:continue
        result=_island_features(total,band,power,f,island,peak)
        if result is not None:return result
    return None

def _island_features(total,band,power,f,idx,peak):
    active=np.zeros(len(total),dtype=bool);active[idx]=True
    # Normalize by the local island's own peak, not later speech.
    peak=float(total[idx].max())

    hi=band(3000,7900)/np.maximum(total,1e-15)
    # Freeze anchor logic: contiguous high-frication >=15 ms,
    # after 40% of active duration and before at least 20 ms of tail.
    mask=active&(hi>=.52)
    # The island may begin with frication: do not enforce a global fractional start.
    # Do not truncate the last frication run to fabricate a tail.
    # Test whether a real lower-frequency segment follows the full run.
    runs=[]
    for k in np.flatnonzero(mask):
        if runs and k==runs[-1][-1]+1:runs[-1].append(k)
        else:runs.append([k])
    runs=[r for r in runs if len(r)>=3]
    if not runs:return None
    s=max(runs,key=lambda r:(len(r),r[-1]))
    q=np.flatnonzero(active & (np.arange(len(total))>s[-1]) & (np.arange(len(total))<=idx[-1]))
    if len(q)<4 or np.count_nonzero(hi[q]<.52)<4:return None
    db=10*np.log10(np.maximum(total/peak,1e-15))
    # Spectral envelope relative to overall band power. End of tail is
    # reference nasal-like region, not a phonetic truth label.
    ratios=np.stack([10*np.log10(np.maximum(band(lo,hi)/np.maximum(total,1e-15),1e-12))
                     for lo,hi in [(80,350),(350,700),(700,1400),(1400,2500),(2500,4000),(4000,7900)]],1)
    thirds=np.array_split(q,3)
    spec=np.concatenate([np.median(ratios[t],axis=0) for t in thirds]+
                        [np.median(ratios[thirds[0]],axis=0)-np.median(ratios[thirds[-1]],axis=0)])
    duration=np.array([(idx[-1]-s[-1])*5.,len(q)*5.,len(s)*5.])
    energy=np.array([np.median(db[t]) for t in thirds])
    return dict(anchor_frame=int(s[-1]),active_end_frame=int(idx[-1]),duration=duration,spectral=spec,joint=np.concatenate([duration,energy,spec]))
