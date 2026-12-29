"""Fixed causal embedding input clock, no future PCM."""
import numpy as np
def windows(pcm,history=12640,hop=1280):
    a=np.asarray(pcm)
    if a.ndim!=1 or a.dtype!=np.int16 or type(history)is not int or type(hop)is not int or history<=0 or hop<=0:raise ValueError('invalid input')
    cuts=np.arange(hop,len(a)+1,hop,dtype=np.int64);p=np.r_[np.zeros(history,np.int16),a]
    return cuts,np.stack([p[t:t+history]for t in cuts]).astype(np.float32)if len(cuts)else np.empty((0,history),np.float32)
