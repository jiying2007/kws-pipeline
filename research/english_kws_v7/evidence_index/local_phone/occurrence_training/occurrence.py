"""Differentiable CTC contains and first-success mass on bounded causal windows."""
import numpy as np, torch
def transition(q,alphabet=40,blank=39,states=None):
 q=tuple(q);k=len(q);K=states or k;assert q and k<=K and blank not in q
 out=np.zeros((K,alphabet),np.int64)
 for j in range(k):
  for c in range(alphabet):
   if c==blank:continue
   seq=q[:j]+(c,);n=max(l for l in range(min(len(seq),k)+1)if not l or seq[-l:]==q[:l]);out[j,c]=K if n==k else n
 return out
def occurrence(p,queries,blank=39):
 """p [B,T,V], normalized each frame. Sum probability directly on first-success transitions."""
 B,T,V=p.shape;K=max(map(len,queries));dev=p.device;dtype=p.dtype
 dest=torch.as_tensor(np.stack([transition(q,V,blank,K)for q in queries]),device=dev)
 nonblank=torch.ones(V,dtype=dtype,device=dev);nonblank[blank]=0
 blankmask=1-nonblank
 a=torch.zeros(B,K,V,device=dev,dtype=dtype);a[:,0,blank]=1
 increments=[]
 for i in range(T):
  r=p[:,i,None,:];tot=a.sum(2,keepdim=True);emit=(tot-a).clamp_min(0)*r*nonblank
  nxt=torch.zeros(B,K+1,V,device=dev,dtype=dtype).scatter_add(1,dest,emit)
  increments.append(nxt[:,K].sum(1))
  a=nxt[:,:K]+a*r*nonblank+tot*r*blankmask
 first=torch.stack(increments,1)
 return first.sum(1),first,a.sum((1,2))
def label_windows(w,lo,hi,guard=4):
 """Presence is not callback eligibility. Guarded disjoint = absent;
 full containment = positive, including late re-observation; rest unknown."""
 w=np.array(w);s=w[:,0];e=s+w[:,1]
 contained=(s<=lo-guard)&(e>=hi+guard)
 disjoint=(e<=lo-guard)|(s>=hi+guard)
 near=(np.maximum(0,np.minimum(e,hi)-np.maximum(s,lo))/(w[:,1]+hi-lo-np.maximum(0,np.minimum(e,hi)-np.maximum(s,lo)))>=.5)&(np.abs(e-hi)<=8)
 assert not np.any(contained&disjoint)
 return contained,disjoint,near
def loss(p,queries,labels,first_mask=None):
 mass,first,remainder=occurrence(p.double(),queries);y=torch.as_tensor(labels,device=p.device,dtype=torch.bool)
 if not y.any()or not (~y).any():raise ValueError('both classes required')
 # Direct transient mass for negative; avoid 1 - success cancellation.
 positive=-torch.log(mass[y]+1e-30).mean();negative=-torch.log(remainder[~y]+1e-30).mean()
 z=(positive+negative)/2
 if first_mask is not None:
  mask=torch.as_tensor(first_mask,device=p.device,dtype=torch.bool)
  use=y&mask.any(1)
  if use.any():
   x=(first*mask).sum(1);z=z+.25*(-torch.log(x[use]+1e-30)+torch.log(mass[use]+1e-30)).mean()
 return z,positive.detach(),negative.detach()
def release_bank(n,k,durations=(6,10,14,18)):
 """Prospective wider TRAIN coverage grid, one fixed duration per 5-frame release."""
 lengths=[k*j for j in durations]
 return np.asarray([(e-l,l)for e in range(0,n+1,5)if(a:=[d for d in lengths if d<=e])for l in[a[(e//5)%len(a)]]],int).reshape(-1,2)
