"""Validate native generator timing as requested-token evidence, not phonetic truth."""
import numpy as np

def validate_native_timing(symbols,ids,stress,durations,inventory,hop,samples):
    x=np.asarray(ids);s=np.asarray(stress);d=np.asarray(durations)
    n=len(symbols)
    if n==0 or tuple(x.shape)!=(n,) or tuple(s.shape)!=(n,) or tuple(d.shape)!=(n,):raise ValueError("shape")
    if not all(np.issubdtype(k.dtype,np.integer)for k in (x,s,d)):raise ValueError("integer timing contract")
    if len(set(inventory))!=len(inventory) or np.any(x<0) or np.any(x>=len(inventory)) or [inventory[i]for i in x]!=list(symbols):raise ValueError("inventory mismatch")
    if np.any(s<0) or np.any(s>2) or np.any(d<0) or not isinstance(hop,int) or hop<=0 or not isinstance(samples,int) or samples!=int(d.sum())*hop:raise ValueError("duration extent")
    boundaries=np.r_[0,np.cumsum(d,dtype=np.int64)]*hop
    # Zero-duration separators are legitimate metadata; no positive-phoneme claim.
    return [(str(z),int(a),int(b))for z,a,b in zip(symbols,boundaries[:-1],boundaries[1:])]
