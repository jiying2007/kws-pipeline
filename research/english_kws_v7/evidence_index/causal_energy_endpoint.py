"""Causal energy fall detector for a bounded verifier window, not VAD truth."""
import numpy as np
def energy_endpoint(pcm,noise_rms=120.,drop_ratio=4.,tail_samples=1600,history_samples=6400):
    a=np.asarray(pcm)
    if a.ndim!=1 or a.dtype!=np.int16 or not np.isfinite(noise_rms) or not np.isfinite(drop_ratio) or noise_rms<=0 or drop_ratio<=1 or type(tail_samples)is not int or type(history_samples)is not int or min(tail_samples,history_samples)<=0 or history_samples<tail_samples:raise ValueError('invalid endpoint contract')
    if len(a)<tail_samples+history_samples:return False
    x=a[-tail_samples-history_samples:-tail_samples].astype(np.float64);y=a[-tail_samples:].astype(np.float64)
    # Max contiguous recent frame RMS, with an absolute floor; no future or normalization by full clip.
    ref=np.sqrt(np.mean(x.reshape(-1,tail_samples)**2,axis=1)).max() if len(x)%tail_samples==0 else np.sqrt(np.mean(x*x))
    tail=np.sqrt(np.mean(y*y))
    return bool(ref>=noise_rms*drop_ratio and tail<=max(noise_rms,ref/drop_ratio))
