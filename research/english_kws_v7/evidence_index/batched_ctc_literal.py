"""Exact batch literal CTC occurrence with an outside-query reset class.
Padding is deterministic blank, not extra audio. Not calibrated KWS confidence.
"""
import numpy as np
from ctc_occurrence import automaton
def batch_mass(logps,q):
 # Valid inputs are finite log posteriors and one nonblank literal query.
 if not logps:raise ValueError("empty batch")
 first=np.asarray(logps[0]);
 if first.ndim!=2 or first.shape[1]<2:raise ValueError("invalid emission")
 C0=first.shape[1]
 if not q or any(not isinstance(k,(int,np.integer)) or not 0<k<C0 for k in q):raise ValueError("invalid query")
 if any(np.asarray(a).ndim!=2 or a.shape[1]!=C0 or not len(a) or not np.isfinite(a).all() for a in logps):raise ValueError("invalid emission")
 return _batch_mass(logps,q)

def _batch_mass(logps,q):
 tokens=sorted(set(q));mp={k:i+1 for i,k in enumerate(tokens)};C=len(tokens)+2
 dst=automaton([tuple(mp[k] for k in q)],C);S=len(dst)
 N=len(logps);T=max(map(len,logps))
 # Outside-query labels can be merged: they reset the literal-prefix automaton, and their repetition cannot create a matching prefix.
 p=np.zeros((T,N,C));p[:,:,0]=1
 for i,x in enumerate(logps):
  a=np.asarray(x,float);b=np.exp(a-a.max(1,keepdims=True));b/=b.sum(1,keepdims=True)
  p[:len(a),i,0]=b[:,0];p[:len(a),i,1:-1]=b[:,tokens]
  other=[k for k in range(1,b.shape[1])if k not in tokens];p[:len(a),i,-1]=b[:,other].sum(1)
 D=np.zeros((N,S,C));D[:,0,0]=1;A=np.zeros(N)
 for r in p:
  total=D.sum(2);n=np.zeros((N,S+1,C));n[:,:S,0]=total*r[:,0,None];n[:,:S,1:]=D[:,:,1:]*r[:,None,1:]
  delta=np.maximum(total[:,:,None]-D[:,:,1:],0)*r[:,None,1:]
  for s in range(S):
   for k in range(C-1):n[:,dst[s,k],k+1]+=delta[:,s,k]
  A+=n[:,S].sum(1);D=n[:,:S]
 if np.max(np.abs(A+D.sum((1,2))-1))>1e-9:raise ValueError('mass conservation')
 return A
