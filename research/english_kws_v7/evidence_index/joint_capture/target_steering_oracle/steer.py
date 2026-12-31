"""Known-geometry diagnostic only, no direction estimation. 32-sample causal common delay."""
import numpy as np
D=32
def tdoa(angle):return 16000*.035*np.sin(np.deg2rad(angle))/343.
def delay(x):return np.pad(x,(D,0))[:len(x)]
def filter_coef(d):
 k=np.arange(65);h=np.sinc(k-(D-d))*np.hanning(65);return h/h.sum()
def quant(x):return np.rint(x).clip(-32768,32767).astype(np.int16)
def apply(x,d):
 if x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(d) or abs(d)>3:raise ValueError("invalid geometry")
 if d==0:return quant((delay(x[:,0]).astype(np.int32)+delay(x[:,1]).astype(np.int32))/2)
 y=np.convolve(x[:,1].astype(float),filter_coef(d))[:len(x)]
 return quant((delay(x[:,0]).astype(float)+y)/2)
