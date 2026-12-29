"""Visible-window ZIPA Stage1 expansion and balanced-label weighting.
Not a streaming cache or claim of exact acoustic alignment."""
import numpy as np

def stage0_length(fbank_frames):
 if type(fbank_frames) is not int or fbank_frames<9:raise ValueError("invalid fbank length")
 return (fbank_frames-7)//2

def expand_stage1(h,fbank_frames):
 a=np.asarray(h)
 n=stage0_length(fbank_frames)
 if a.ndim!=2 or a.shape[1]!=256 or not np.isfinite(a).all() or not 0<=2*len(a)-n<=2:raise ValueError("invalid stage1 representation")
 return np.repeat(a,2,axis=0)[:n].astype(np.float32)

def balanced_weights(counts):
 if not counts or any(type(k)is not int or not 1<=k<=39 or type(v)is not int or v<=0 for k,v in counts.items()):raise ValueError("invalid label counts")
 x={k:1/np.sqrt(v)for k,v in counts.items()};mean=sum(x[k]*v for k,v in counts.items())/sum(counts.values())
 return {k:float(w/mean)for k,w in x.items()}
