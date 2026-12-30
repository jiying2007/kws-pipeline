"""Strictly preceding-frame reference selection and fixed-dimensional subtraction."""
import numpy as np
def previous_centers(length,start,end,critical_first,hop=320,half=200):
 end=min(end,critical_first-half)
 centers=np.arange(half,length-half,hop)
 centers=centers[(centers-half>=start)&(centers+half<=end)]
 if centers.size==0:raise ValueError('no strictly preceding carrier frame')
 return centers
def subtract_prefix(features,reference,keep_energy=False):
 x=np.asarray(features);r=np.asarray(reference)
 if x.ndim<2 or x.shape[:-2]+(x.shape[-1],)!=r.shape:raise ValueError('invalid feature/reference shape')
 if not np.isfinite(x).all() or not np.isfinite(r).all():raise ValueError('nonfinite')
 if keep_energy:r=np.concatenate([r[...,:-1],np.zeros_like(r[...,-1:])],axis=-1)
 return x-r[...,None,:]
