"""Use explicit, externally verified sample bounds for an offline tail probe.

The result is local to the supplied interval; it does not provide a
segmentation algorithm, a streaming detection decision or phonetic truth.
"""
import numpy as np
from tail_spectral_probe import tail_features

def bounded_tail_features(pcm, start, end, sr=16000):
    x=np.asarray(pcm)
    if x.ndim!=1 or type(start) is not int or type(end) is not int:
        raise ValueError("mono PCM and integer sample bounds required")
    if not 0<=start<end<=len(x) or end-start<320 or sr!=16000:
        raise ValueError("invalid 16k sample bounds")
    # Window completion uses known zero extension, never samples outside
    # the verified interval. Anchor frame is relative to interval start.
    return tail_features(np.pad(x[start:end],(0,320)),sr)
