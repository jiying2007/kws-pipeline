"""Research candidate: causal noise step tracking with spectral-shape evidence.
No ability to distinguish identical PCM. Startup floor assumes initial short quiet context.
A candidate cannot promote from energy-only evidence.
"""
from collections import deque
import math
import numpy as np
from adaptive_energy_endpoint import AdaptiveEndpoint
class NoiseJumpEndpoint:
 def __init__(self, warm_blocks=4, recovery_blocks=25, distance=.22):
  self.base=AdaptiveEndpoint(warm_blocks=warm_blocks)
  self.warm_blocks=warm_blocks;self.recovery_blocks=recovery_blocks;self.distance=distance
  self.template=None;self.shape_history=deque(maxlen=100);self.recovery=deque(maxlen=recovery_blocks)
  self.reset_count=0
  self.window=np.hanning(320)
 def step(self,pcm):
  a=np.asarray(pcm,dtype=np.float64)
  if a.shape!=(320,) or not np.isfinite(a).all():raise ValueError('block')
  a=a/32768.;db=float(20*np.log10(max(1e-6,np.sqrt(np.mean(a*a)))))
  p=np.abs(np.fft.rfft(a*self.window))**2
  band=np.array([p[l:r].sum() for l,r in ((1,5),(5,10),(10,20),(20,40),(40,80),(80,121),(121,161))])
  shape=band/max(1e-12,float(band.sum()))
  d=self.base.det
  if len(self.base.history)<self.warm_blocks:
   self.shape_history.append(shape)
  elif d.start is None and db<max(-75.,self.base.floor+9):
   self.shape_history.append(shape)
  if self.shape_history:
   self.template=np.mean(self.shape_history,axis=0)
  similar=self.template is not None and np.abs(shape-self.template).sum()<=self.distance
  candidate=similar and db>=self.base.floor+9 and len(self.base.history)>=self.warm_blocks
  if candidate:
   self.recovery.append(db)
  else:self.recovery.clear()
  # A full sustained, spectrally similar plateau becomes a noise-step hypothesis.
  # Never rewrite a past callback; change floor for the next block only.
  if len(self.recovery)==self.recovery_blocks and max(self.recovery)-min(self.recovery)<=4.0:
   self.base.history.clear();self.base.history.extend(self.recovery);self.recovery.clear();self.reset_count+=1
  return self.base.step(db)

class AveragedNoiseJumpEndpoint(NoiseJumpEndpoint):
 """Aggregate 25 *completed* blocks before deciding shape similarity."""
 def __init__(self):
  super().__init__()
  self.candidate_shapes=deque(maxlen=self.recovery_blocks)
 def step(self,pcm):
  a=np.asarray(pcm,dtype=np.float64)
  if a.shape!=(320,) or not np.isfinite(a).all():raise ValueError('block')
  a=a/32768.;db=float(20*np.log10(max(1e-6,np.sqrt(np.mean(a*a)))))
  p=np.abs(np.fft.rfft(a*self.window))**2
  band=np.array([p[l:r].sum() for l,r in ((1,5),(5,10),(10,20),(20,40),(40,80),(80,121),(121,161))])
  shape=band/max(1e-12,float(band.sum()))
  d=self.base.det
  if len(self.base.history)<self.warm_blocks or (d.start is None and db<max(-75.,self.base.floor+9)):
   self.shape_history.append(shape)
  if self.shape_history:self.template=np.mean(self.shape_history,axis=0)
  if db>=self.base.floor+9 and len(self.base.history)>=self.warm_blocks:
   self.recovery.append(db);self.candidate_shapes.append(shape)
  else:self.recovery.clear();self.candidate_shapes.clear()
  if len(self.recovery)==self.recovery_blocks and self.template is not None:
   similar=np.abs(np.mean(self.candidate_shapes,axis=0)-self.template).sum()<=self.distance
   if similar and max(self.recovery)-min(self.recovery)<=4:
    self.base.history.clear();self.base.history.extend(self.recovery);self.recovery.clear();self.candidate_shapes.clear();self.reset_count+=1
  return self.base.step(db)
