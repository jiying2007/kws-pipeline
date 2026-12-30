"""Orthonormal Mel decomposition into 39 zero-mean coordinates and one log-energy coordinate."""
import numpy as np
def basis(n=40):
 if n<2:raise ValueError('need at least two bands')
 u=np.ones(n)/np.sqrt(n);e=np.zeros(n);e[-1]=1;v=u-e;return np.eye(n)-2*np.outer(v,v)/np.dot(v,v)
def decompose(logmel):
 x=np.asarray(logmel,dtype=np.float64)
 if x.ndim<1 or not np.isfinite(x).all():raise ValueError('bad logmel')
 return x@basis(x.shape[-1])
def slot_snr(clean,noise,lo,hi):
 c=np.asarray(clean,dtype=float);n=np.asarray(noise,dtype=float)
 if c.shape!=n.shape or not 0<=lo<hi<=len(c):raise ValueError('invalid interval')
 a=np.sum(c[lo:hi]**2);b=np.sum(n[lo:hi]**2)
 if a<=0 or b<=0:return None
 return float(10*np.log10(a/b))
