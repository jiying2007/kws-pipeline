"""Numerically matched vectorized token summaries for all-query streaming evaluation."""
import numpy as np
class VisibleWindow:
 def __init__(self,x,p,prep):
  self.x=x;self.p=p;self.prep=prep
  self.cs=np.vstack([np.zeros((1,x.shape[1]),np.float64),np.cumsum(x,axis=0,dtype=np.float64)])
  self.r1=np.argmax(p[:,1:],axis=1)+1;self.top=p[np.arange(len(p)),self.r1];v=p[:,1:].copy();v[np.arange(len(p)),self.r1-1]=-np.inf;self.second=v.max(1);self.t=np.arange(len(p))
 def summary(self,align,q,recent=4):
  result=align.solve(self.p,q,recent)
  if result is None:return None
  score,a,b=result;q=np.asarray(q,int);n=b-a+1;mean=(self.cs[b+1]-self.cs[a])/n[:,None]
  mask=(self.t[None,:]>=a[:,None])&(self.t[None,:]<=b[:,None]);v=self.p[:,q].T
  rival=np.where(self.r1[None,:]==q[:,None],self.second[None,:],self.top[None,:])
  vf=np.where(mask,v,-np.inf).max(1);vm=np.where(mask,v,0).sum(1)/n
  m1=np.where(mask,v-rival,0).sum(1)/n;m0=np.where(mask,v-self.p[:,0],0).sum(1)/n
  local=np.column_stack([vf,vm,m1,m0,np.log1p(n),np.arange(len(q))/max(1,len(q)-1)]);f=np.column_stack([mean,local]).astype(np.float32);span=int(b[-1]-a[0]+1)
  g=np.asarray([score/len(q),f[:,-6].mean(),f[:,-6].min(),f[:,-4].mean(),f[:,-4].min(),np.log1p(span/len(q)),(span-n.sum())/span],np.float32)
  return f,g,a,b
