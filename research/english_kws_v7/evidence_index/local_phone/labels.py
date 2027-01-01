"""Causal frame supervision from native marks: only known overlapping phone
intervals and explicitly owned outer padding; internal unknowns stay masked."""
import numpy as np
def targets(r,n,width=320,lag=640):
 t=(np.arange(n)+1)*160-lag;left=t-width/2;right=t+width/2;y=np.zeros((n,40),np.float32);off=r['mark_offset']
 for a,b,p in r['marks']:
  if b<a or not 0<=p<39:raise ValueError('mark')
  w=np.maximum(0,np.minimum(right,b+off)-np.maximum(left,a+off))/width
  y[:,p]+=w.astype(np.float32)
 # Explicit external padding, not internal TTS gap or arbitrary OTHER.
 blank=((right<=off)&(left>=0))|((left>=off+r['raw_samples'])&(right<=r['samples']))
 y[blank,39]=1
 total=y.sum(1);valid=total>=.5;out=np.zeros_like(y);out[valid]=y[valid]/total[valid,None]
 return out,valid
def interval_mask(r,n,k,pad=0,lag=640):
 if not r['qualified']or len(r['body_marks'])!=len(r['qs'][r['role']]):return np.zeros(n,bool)
 a,b,p=r['body_marks'][k];t=(np.arange(n)+1)*160-lag
 if b<=a:return np.zeros(n,bool)
 return (t>=a+r['mark_offset']-pad)&(t<b+r['mark_offset']+pad)
