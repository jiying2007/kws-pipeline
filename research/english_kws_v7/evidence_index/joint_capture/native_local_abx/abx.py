"""Fixed angular-DTW ABX distance, deterministic tie treatment."""
import numpy as np

def angular_dtw(a,b):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
 if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('invalid sequences')
 na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1)
 sim=(a@b.T)/np.maximum(na[:,None]*nb[None,:],1e-12)
 sim[(na[:,None]==0)&(nb[None,:]==0)]=1
 cost=np.arccos(np.clip(sim,-1,1))/np.pi
 dp=np.full((len(a)+1,len(b)+1),np.inf);steps=np.zeros(dp.shape,int);dp[0,0]=0
 for i in range(1,len(a)+1):
  for j in range(1,len(b)+1):
   z=min(((dp[i-1,j-1],steps[i-1,j-1],0),(dp[i-1,j],steps[i-1,j],1),(dp[i,j-1],steps[i,j-1],2)))
   dp[i,j]=z[0]+cost[i-1,j-1];steps[i,j]=z[1]+1
 return float(dp[-1,-1]/steps[-1,-1])

def credit(dmatch,dfoil,eps=1e-9):
 if not np.isfinite([dmatch,dfoil]).all():raise ValueError('nonfinite')
 if abs(dmatch-dfoil)<=eps:return .5
 return float(dmatch<dfoil)

def choose_windows(anchor,start,end,frames):
 centers=200+320*np.arange(frames);valid=np.flatnonzero((centers>=start)&(centers<end))
 if anchor is None or len(valid)<7:return None,None
 mid=int(np.argmin(abs(centers-anchor)));lo,hi=int(valid[0]),int(valid[-1])+1;first=max(lo,min(mid-3,hi-7));critical=(first,first+7)
 candidates=[j for j in range(lo,hi-6) if j+7<=first or j>=first+7]
 adj=min(candidates,key=lambda j:(abs(j-first),j)) if candidates else None
 return critical,None if adj is None else (adj,adj+7)
