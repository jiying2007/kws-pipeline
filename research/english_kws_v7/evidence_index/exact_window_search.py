"""Independent exhaustive age-window oracle and fixed research event arms.
No threshold fitting, acoustic endpoint truth or natural false-alarm inference.
"""
import numpy as np

def exhaustive_age_scores(x,W):
 x=np.asarray(x,dtype=np.float64)
 if x.ndim!=2 or not x.size or not np.isfinite(x).all() or type(W)!=int or W<x.shape[1]:raise ValueError("invalid query geometry")
 # Exhaustive independent fixed-start scans. Every lane initialized independently,
 # and every legal endpoint retained. No circular indexing or merged starts.
 T,S=x.shape;out=np.full((T,W),-np.inf);counts=np.zeros(W,dtype=np.float32)
 for a in range(S,W):counts[a]=counts[a-1]+np.log(np.float32(a)/np.float32(a+1-S))
 # vectorize independent windows across starts, iterate age; direct age array, not ring
 state=np.full((T,S),-np.inf);state[:,0]=x[:,0]
 if S==1:out[:,0]=state[:,0]
 for a in range(1,min(W,T)):
  state= x[a:]+np.logaddexp(state[:-1],np.pad(state[:-1,:-1],((0,0),(1,0)),constant_values=-np.inf))
  if a+1>=S:out[a:,a]=(state[:,-1]-counts[a])/(a+1)
 return out

def query_events(scores,local,bias,delivery):
 scores=np.asarray(scores,dtype=float);local=np.asarray(local,dtype=float);delivery=np.asarray(delivery)
 if scores.ndim!=2 or not scores.size or local.ndim!=2 or local.shape[0]!=len(scores) or local.shape[1]<2 or delivery.shape!=(len(scores),) or not np.isfinite(local).all() or np.isnan(scores).any() or np.isposinf(scores).any() or not np.isfinite(bias) or np.any(np.diff(delivery)<0):raise ValueError("invalid event inputs")
 W=scores.shape[1]
 T=len(scores);valid=np.isfinite(scores);best_age=np.argmax(scores,axis=1)+1;best=np.max(scores,axis=1)*4+bias;start=np.arange(T)+1-best_age
 high=best>0;end_ok=local[:,-1]>=np.max(local[:,:-1],axis=1)
 # Fixed rules declared before any fresh scoring. Zero logit threshold, no age tuning.
 masks={'rise':high,'end':high&end_ok,'two':high,'end-two':high&end_ok}
 events={}
 for name,m in masks.items():
  z=[];run=0;fired=False
  for t,b in enumerate(m):
   if not b:run=0;fired=False;continue
   run+=1
   if not fired and run>=(2 if 'two'in name else 1):
    z.append(dict(tick=t,score=float(best[t]),start_tick=int(start[t]),sample=int(delivery[t])));fired=True
  events[name]=z
 # Boundary-confirmation delay: one event per high episode, actual emission
 # on falling score or 2 frames since running maximum. No future timestamp.
 z=[];peak=None;fired=False
 for t,b in enumerate(high):
  if b and (peak is None or best[t]>best[peak]):peak=t
  if peak is not None and not fired and (not b or t-peak>=2):
   z.append(dict(tick=t,score=float(best[peak]),start_tick=int(start[peak]),sample=int(delivery[t])));fired=True
  if not b:peak=None;fired=False
 events['peak-delay']=z
 # Keep event logic isolated from age stride: approximate start stride 2 is
 # evaluated at unchanged threshold; no re-training or promotion.
 stride=scores.copy();stride[(np.arange(T)[:,None]-np.arange(W)[None,:])%2!=0]=-np.inf
 st=np.max(stride,axis=1)*4+bias;on=st>0
 events['stride2']=[dict(tick=int(t),score=float(st[t]),start_tick=int(t-np.argmax(stride[t])),sample=int(delivery[t]))for t in np.where(on&~np.r_[False,on[:-1]])[0]]
 return events,dict(high_ticks=int(high.sum()),opportunities=int(valid.sum()),above=int((scores*4+bias>0).sum()),stride_missed_high_ticks=int((high&~on).sum()))
