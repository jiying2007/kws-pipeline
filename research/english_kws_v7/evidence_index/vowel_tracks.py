"""Audio-only formant feasibility check for isolated vowel-bearing words.

No ASR reference or learned boundary is used. A rejected track is unknown,
not a pronunciation failure. Intended for prospective matched controls.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import solve_toeplitz

def formant_candidates(a,rate):
    """Positive-imaginary LPC roots, with conventional stability/bandwidth checks."""
    z=np.roots(np.asarray(a,dtype=float))
    f=np.angle(z[np.imag(z)>0])*rate/(2*np.pi);bw=-rate*np.log(np.abs(z[np.imag(z)>0]))/np.pi
    return sorted((float(x),float(y)) for x,y in zip(f,bw) if 150<=x<=3500 and 0<y<=450)
def formants(frame,sr=10000,order=12):
    x=np.asarray(frame,dtype=float)
    if len(x)<=order+3 or not np.isfinite(x).all():return None
    x=x-x.mean();x=np.r_[x[0],x[1:]-.97*x[:-1]]*np.hamming(len(x))
    ac=np.correlate(x,x,'full')[len(x)-1:len(x)+order]
    if ac[0]<1e-9:return None
    try:
        a=solve_toeplitz(ac[:-1]+np.r_[ac[0]*1e-6,np.zeros(order-1)],-ac[1:])
    except (np.linalg.LinAlgError,ValueError):return None
    cand=formant_candidates(np.r_[1,a],sr)
    if len(cand)<2:return None
    f1,f2=cand[0][0],cand[1][0]
    if not 180<=f1<=1200 or not 600<=f2<=3200 or f2-f1<250:return None
    return (f1,f2)
def region(mask,min_frames=7):
    """Longest contiguous valid run; reject ambiguous equally strong run."""
    a=np.asarray(mask,bool);ii=np.flatnonzero(a)
    if len(ii)==0:return None
    runs=np.split(ii,np.flatnonzero(np.diff(ii)>1)+1);runs=sorted(runs,key=len,reverse=True)
    if len(runs[0])<min_frames or len(runs)>1 and len(runs[1])>=.85*len(runs[0]):return None
    return (int(runs[0][0]),int(runs[0][-1])+1)
def measure(samples,sr=10000):
    """Input fixed 10-kHz mono PCM. Returns region and three position medians."""
    x=np.asarray(samples,dtype=float)
    if sr!=10000 or x.ndim!=1 or not np.isfinite(x).all() or len(x)<300:return dict(status='UNKNOWN_INPUT')
    frames=np.lib.stride_tricks.sliding_window_view(x,300)[::50]
    rms=np.sqrt(np.mean(frames**2,axis=1));peak=float(np.percentile(rms,95))
    if peak<1e-5:return dict(status='UNKNOWN_ENERGY')
    periodic=[]
    for y in frames:
        y=y-y.mean();a=np.correlate(y,y,'full')[len(y)-1:];den=a[0]
        periodic.append(float(np.max(a[28:144])/den) if den>1e-9 else 0.)
    # Audio-only fixed energy + periodicity gate; consonants may still be included.
    bounds=region((rms>=peak*10**(-18/20))&(np.array(periodic)>=.45),min_frames=7)
    if bounds is None:return dict(status='UNKNOWN_REGION',total_frames=len(frames))
    lo,hi=bounds;positions=[];valid=0
    for frac in (.25,.5,.75):
        center=int(round(lo+frac*(hi-lo-1)));vals=[]
        for i in range(max(lo,center-2),min(hi,center+3)):
            a=formants(frames[i],sr,10);b=formants(frames[i],sr,12)
            if a is not None and b is not None and abs(a[0]-b[0])<=150 and abs(a[1]-b[1])<=250:vals.append([(a[j]+b[j])/2 for j in range(2)])
        if len(vals)>=2:
            positions.append(dict(fraction=frac,f1=float(np.median([v[0] for v in vals])),f2=float(np.median([v[1] for v in vals])),valid_frames=len(vals)));valid+=1
        else:positions.append(dict(fraction=frac,f1=None,f2=None,valid_frames=len(vals)))
    return dict(status='MEASURED' if valid>=2 else 'UNKNOWN_TRACK',region_start_s=lo*.005,region_stop_s=hi*.005,region_duration_s=(hi-lo)*.005,positions=positions)
