"""Raw energy receipt and caller-specified abstention before RMS scaling.
No product threshold is selected or validated here.
"""
import numpy as np
def energy_receipt(x,min_rms,max_gain):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]==0 or not np.isfinite(x).all() or not np.isfinite([min_rms,max_gain]).all() or min_rms<=0 or max_gain<1:raise ValueError('invalid window or guard')
    rms=np.sqrt(np.mean(x*x,axis=1));gain=np.divide(1.,rms,out=np.full_like(rms,np.inf),where=rms>0)
    eligible=(rms>=min_rms)&(gain<=max_gain)
    # Ineligible rows remain unnormalised; caller must not score them.
    return rms,gain,eligible
