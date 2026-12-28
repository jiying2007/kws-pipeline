"""Offline onset cue measurement with explicit coverage and reference energy.

A supplied time is a synthetic publisher event, not independently recognized
speech. Derivation uses full original waveform and is not a streaming feature.
"""
import numpy as np

def active_reference(wave,rate=16000):
    """Return fixed active sample power; relative -35 dB peak sample power.

    Sample mask is independent of sample origin and exactly invariant to
    appending/prepending zeros. This is not a VAD or causal normalizer.
    """
    x=np.asarray(wave,dtype=np.float64)
    if x.ndim!=1 or not len(x) or rate!=16000 or not np.isfinite(x).all():raise ValueError("invalid waveform")
    sq=x*x;peak=float(sq.max())
    if peak<=0:raise ValueError("silent waveform")
    active=sq>=peak*10**(-3.5);return float(sq[active].mean()),int(active.sum())

def onset_windows(wave,center_s,reference_power,rate=16000):
    """Three 25ms windows with explicit missing offsets, no padded data.

    Power is referenced to supplied positive mean-square power. Existing
    high-band/overall metrics are comparable to the prior cue implementation
    when reference_power is the complete waveform mean-square.
    """
    x=np.asarray(wave,dtype=np.float64)
    if x.ndim!=1 or not len(x) or rate!=16000 or not np.isfinite(x).all() or not np.isfinite(center_s) or not np.isfinite(reference_power) or reference_power<=0:raise ValueError("invalid waveform or reference")
    N=400;win=np.hanning(N);freq=np.fft.rfftfreq(512,1/rate);scale=2/(512*np.sum(win*win));hi=(freq>=2000)&(freq<7500);eps=reference_power*1e-10
    rows=[]
    for k in (-1,0,1):
        center=int(round(center_s*rate))+160*k;st=center-200;en=st+N
        if st<0 or en>len(x):
            rows.append(dict(offset_ms=k*10,valid=False,reason='outside_original_waveform'));continue
        frame=x[st:en];sp=np.abs(np.fft.rfft(frame*win,n=512))**2*scale
        rows.append(dict(offset_ms=k*10,valid=True,high_rel_db=float(10*np.log10((sp[hi].sum()+eps)/reference_power)),level_rel_db=float(10*np.log10((np.mean(frame*frame)+eps)/reference_power))))
    return rows

def interval_flux_band(wave,start_s,end_s,reference_power,rate=16000):
    """Fixed 10ms Hann windows/5ms hop entirely inside supplied interval.

    Return all high-band observations and median/peak gap; no label-based
    adaptive windows, no release classification, no padding. Caller can
    compare sustained interval and separate release event.
    """
    x=np.asarray(wave,dtype=np.float64)
    if x.ndim!=1 or not len(x) or rate!=16000 or not np.isfinite(x).all() or not np.isfinite(start_s) or not np.isfinite(end_s) or start_s>=end_s or not np.isfinite(reference_power) or reference_power<=0:raise ValueError("invalid interval")
    N=160;win=np.hanning(N);nfft=256;freq=np.fft.rfftfreq(nfft,1/rate);scale=2/(nfft*np.sum(win*win));hi=(freq>=2000)&(freq<7500);eps=reference_power*1e-10
    lo=max(0,int(np.ceil(start_s*rate)));high=min(len(x),int(np.floor(end_s*rate)))
    centers=[];values=[]
    for st in range(lo,high-N+1,80):
        f=x[st:st+N];sp=abs(np.fft.rfft(f*win,n=nfft))**2*scale
        centers.append((st+79.5)/rate);values.append(float(10*np.log10((sp[hi].sum()+eps)/reference_power)))
    return dict(centers_s=centers,high_rel_db=values,median_db=float(np.median(values)) if values else None,peak_db=max(values) if values else None)

def interval_nasal_ratio(wave,start_s,end_s,reference_power,rate=16000):
    """Fixed 10ms/5ms band-ratio windows inside supplied sonorant hold.

    Returns mid (500–3500 Hz) versus low (80–500 Hz) energy ratio, not
    nasal or rhotic classification. Reference only sets numerical floor.
    """
    x=np.asarray(wave,dtype=np.float64)
    if x.ndim!=1 or not len(x) or rate!=16000 or not np.isfinite(x).all() or not np.isfinite(start_s) or not np.isfinite(end_s) or start_s>=end_s or not np.isfinite(reference_power) or reference_power<=0:raise ValueError("invalid interval")
    N=160;win=np.hanning(N);nfft=256;freq=np.fft.rfftfreq(nfft,1/rate);scale=2/(nfft*np.sum(win*win));lo=(freq>=80)&(freq<500);mid=(freq>=500)&(freq<3500);eps=reference_power*1e-10
    low=max(0,int(np.ceil(start_s*rate)));high=min(len(x),int(np.floor(end_s*rate)));centers=[];values=[]
    for st in range(low,high-N+1,80):
        f=x[st:st+N];sp=abs(np.fft.rfft(f*win,n=nfft))**2*scale
        centers.append((st+79.5)/rate);values.append(float(10*np.log10((sp[mid].sum()+eps)/(sp[lo].sum()+eps))))
    return dict(centers_s=centers,ratio_db=values,median_db=float(np.median(values)) if values else None)
