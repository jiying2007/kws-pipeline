"""Research helper: expand one token's latent time region without remapping others."""
import numpy as np

def extend_token_noise(noise,durations,index,new_length,extra):
    x=np.asarray(noise);w=np.asarray(durations,dtype=np.int64);u=np.asarray(extra)
    if x.ndim!=3 or w.ndim!=1 or len(w)==0 or np.any(w<=0) or not 0<=index<len(w):
        raise ValueError("invalid input")
    if not np.isfinite(x).all() or not np.isfinite(u).all() or new_length<=w[index]:
        raise ValueError("invalid extension")
    total=int(w.sum());delta=int(new_length-w[index]);newtotal=total+delta
    if x.shape[-1]!=(total+3)//4*4 or u.shape!=x.shape[:2]+(delta,):
        raise ValueError("incompatible shape")
    start=int(w[:index].sum());mid=start+int(w[index])//2
    y=np.zeros(x.shape[:2]+((newtotal+3)//4*4,),dtype=x.dtype)
    y[...,:mid]=x[...,:mid]
    y[...,mid:mid+delta]=u
    y[...,mid+delta:newtotal]=x[...,mid:total]
    # Invalid padding remains outside the mask, not a copied acoustic token.
    return y
