"""Synthesis-native ID durations are timing receipts, not pronunciation truth."""
import numpy as np
def sample_ranges(durations,id_ranges,hop,out_rate,model_rate,pad,total_samples):
    d=np.asarray(durations,float)
    if d.ndim!=1 or not np.isfinite(d).all() or np.any(d<0) or np.any(d!=np.rint(d)) or min(hop,out_rate,model_rate)<=0 or pad<0:raise ValueError("invalid native duration")
    if int(d.sum())*hop!=total_samples:raise ValueError("waveform/duration mismatch")
    cum=np.r_[0,np.cumsum(d,dtype=np.int64)]
    out=[]
    for a,b in id_ranges:
        if not 0<=a<=b<=len(d):raise ValueError("invalid token range")
        out.append((pad+round(int(cum[a])*hop*out_rate/model_rate),pad+round(int(cum[b])*hop*out_rate/model_rate)))
    return out
