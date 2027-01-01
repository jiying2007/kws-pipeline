"""Sample-domain same-noise tail relief and equal-energy carrier sham."""
import numpy as np

def taper(n,edge=160):
 if n<2:raise ValueError('short window')
 e=min(edge,n//2);w=np.ones(n,np.float64);r=.5-.5*np.cos(np.pi*np.arange(e)/max(1,e-1));w[:e]=r;w[-e:]=r[::-1];return w

def mask_for(n,span):
 a,b=span
 if not 0<=a<b<=n:raise ValueError('span')
 z=np.zeros(n,np.float64);z[a:b]=taper(b-a);return z

def removed(u,w,a):return float(np.sum(u*u*(2*a*w-a*a*w*w)))

def common_relief(noise,tail,sham,fraction=.9):
 u=np.asarray(noise,np.float64);a=mask_for(len(u),tail);b=mask_for(len(u),sham)
 if np.any((a>0)&(b>0)):raise ValueError('overlap')
 e1,e2=removed(u,a,1.),removed(u,b,1.);target=fraction*min(e1,e2)
 if target<=0:raise ValueError('infeasible')
 def solve(w):
  lo,hi=0.,1.
  for _ in range(60):
   md=(lo+hi)/2
   if removed(u,w,md)<target:lo=md
   else:hi=md
  return (lo+hi)/2
 k,j=solve(a),solve(b);ta=u*(1-k*a);sh=u*(1-j*b);err=abs(removed(u,a,k)-removed(u,b,j))
 if err>max(1e-8,target*1e-10):raise ValueError('energy mismatch')
 return ta,sh,dict(target_removed=target,tail_alpha=k,sham_alpha=j,tail_max=e1,sham_max=e2,float_energy_relerr=err/target)
