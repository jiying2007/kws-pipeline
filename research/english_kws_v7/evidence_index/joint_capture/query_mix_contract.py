"""Synthetic paired source fixture; labels are exact intended canonical sequential phone paths.
No voice identity, loudness, source position, or endpoints are inputs to the detector."""
import numpy as np
from geometry import delay
H=160;W=16000*.035/343
def contiguous(query,path):
 q=tuple(query);p=tuple(path)
 if not q:return False
 return any(p[i:i+len(q)]==q for i in range(len(p)-len(q)+1))
def can_pair(a,b):
 return a['family']!=b['family'] and not contiguous(a['phones'],b['phones']) and not contiguous(b['phones'],a['phones'])
def mix_pair(x,y,rng,sir,angles,coinc=False,quiet=False,clean_only=False,force_overlap=False):
 """Return 2ch int16 exact sum, separate mono mic0 references, physical source endpoints.
 Fixed 32-sample physical simulation offset, no postmix channel normalization."""
 x=x.astype(np.float64)/32768;y=y.astype(np.float64)/32768 if y is not None else np.zeros(1)
 a=int(rng.integers(2400,12800));b=int(rng.integers(2400,12800))
 if force_overlap:b=max(1600,a+int(rng.integers(-1280,1281)))
 if quiet:b=a+len(x)+int(rng.integers(3200,6400))
 if clean_only:b=0;y=np.zeros(1)
 n=max(a+len(x),b+len(y))+int(rng.integers(9600,14400));n=int(np.ceil(n/H))*H
 s0=np.zeros(n);s1=np.zeros(n);s0[a:a+len(x)]=x;s1[b:b+len(y)]=y
 if not clean_only:
  g=np.linalg.norm(x)/max(np.linalg.norm(y),1e-9)*10**(-sir/20);s1*=g
 d0=W*np.sin(angles[0]*np.pi/180);d1=W*np.sin((angles[0]if coinc else angles[1])*np.pi/180)
 skew=float(rng.choice([-.5,0,.5]));r0=np.stack([delay(s0,32),delay(s0,32+d0+skew)],1);r1=np.stack([delay(s1,32),delay(s1,32+d1+skew)],1)
 g=min(.97/max(np.max(np.abs(r0+r1)),np.max(np.abs(r0)),np.max(np.abs(r1)),1e-9),1.)*10**(int(rng.choice([-6,0,-12]))/20)
 # Quantize components first; integer sum exactly decomposes. Common gain avoids clipping; all PCM inputs frozen.
 q=lambda p:np.rint(p*g*32768).astype(np.int16)
 u=q(r0);v=q(r1);tmp=u.astype(np.int32)+v.astype(np.int32);assert np.max(np.abs(tmp))<=32767
 mix=tmp.astype(np.int16);return mix,u,v,(a+32,a+len(x)+32),(b+32,b+len(y)+32),skew
