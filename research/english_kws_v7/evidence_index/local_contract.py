"""Receptive field and rowwise dynamic range primitives."""
import numpy as np
def receptive_field(layers):
    r=j=1
    for k,s,d,left,right in layers:
        if any(type(x)is not int for x in (k,s,d,left,right))or min(k,s,d)<=0 or left!=0 or right!=0:raise ValueError('only valid temporal layers')
        r+=(k-1)*d*j;j*=s
    return r,j
def sample_support(r,fft=512,hop=160):
    if any(type(x)is not int or x<=0 for x in (r,fft,hop)):raise ValueError('invalid geometry')
    return fft+(r-1)*hop
def rowwise_topdb(mel,db=80.0):
    x=np.asarray(mel)
    if x.ndim<2 or len(x)==0 or not np.isfinite(x).all()or not np.isfinite(db)or db<0:raise ValueError('invalid mel')
    return np.maximum(x,np.max(x,axis=tuple(range(1,x.ndim)),keepdims=True)-db)
