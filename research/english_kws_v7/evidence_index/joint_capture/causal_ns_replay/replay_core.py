"""Causal matched-clock PCM comparison. No future samples are used."""
import numpy as np
def delay_pcm(x, delay):
    if x.ndim != 1 or x.dtype != np.int16 or not 0 <= delay < len(x):
        raise ValueError("invalid PCM/delay")
    return np.concatenate((np.zeros(delay,dtype=np.int16), x[:len(x)-delay])) if delay else x.copy()
def blend_pcm(raw,enhanced):
    if raw.shape != enhanced.shape or raw.dtype != np.int16 or enhanced.dtype != np.int16:
        raise ValueError("mismatched PCM")
    return np.rint((raw.astype(np.int32)+enhanced.astype(np.int32))/2).astype(np.int16)
