"""Exact CTC sequence probability and Viterbi state spans for diagnosis."""
import numpy as np
def logsoftmax(x):
 x=np.asarray(x,float);m=x.max(axis=1,keepdims=True);z=x-m
 return z-np.log(np.exp(z).sum(axis=1,keepdims=True))
def ctc(path,p):
 y=tuple(path);n=2*len(y)+1
 if not y or p.ndim!=2 or not len(p) or any(k<1 or k>=p.shape[1]for k in y):raise ValueError('CTC path')
 labels=np.zeros(n,dtype=int);labels[1::2]=y
 s=np.full(n,-np.inf);v=s.copy();s[:2]=p[0,labels[:2]];v[:2]=s[:2]
 back=np.full((len(p),n),-1,int)
 for t in range(1,len(p)):
  u=np.full(n,-np.inf);w=u.copy()
  for k in range(n):
   q=[k]
   if k:q.append(k-1)
   if k>=2 and labels[k]!=0 and labels[k]!=labels[k-2]:q.append(k-2)
   w[k]=v[q].max()+p[t,labels[k]];back[t,k]=q[int(np.argmax(v[q]))]
   u[k]=np.logaddexp.reduce(s[q])+p[t,labels[k]]
  s,v=u,w
 k=n-2+int(v[-1]>v[-2]);best=float(v[k]);total=float(np.logaddexp(s[-2],s[-1]))
 if not np.isfinite(best):return total,best,None
 states=[k]
 for t in range(len(p)-1,0,-1):k=back[t,k];states.append(k)
 states=np.array(states[::-1]);spans=[]
 for i in range(len(y)):
  z=np.flatnonzero(states==2*i+1)
  if not len(z):raise RuntimeError('invalid Viterbi history')
  spans.append((int(z[0]),int(z[-1])+1))
 return total,best,spans
