"""Fixed-shape finite-support frame window for a stride-two local front end."""
import numpy as np
def tile_for_row(features,k,available_samples):
    a=np.asarray(features)
    if a.ndim!=2 or a.shape[1]!=80 or not np.isfinite(a).all() or k<0:raise ValueError("features")
    if available_samples<320*k+2520:raise ValueError("incomplete physical support")
    start=2*max(0,k-3);end=2*k+15
    if not 0<=start<end<=len(a) or end-start>21:raise ValueError("insufficient fbank rows")
    tile=np.zeros((1,21,80),np.float32);tile[0,:end-start]=a[start:end]
    return tile,min(k,3)
