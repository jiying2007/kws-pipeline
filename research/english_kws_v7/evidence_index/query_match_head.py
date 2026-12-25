"""Reusable query scoring head, exact gradient through ordered alignment."""
import numpy as np
from monotonic_query_match import monotone_score,bag_score,context_indices,binary_logistic
def init_head(d,seed=600001,prior=None):
 rng=np.random.default_rng(seed);D=43
 p=dict(A=rng.normal(0,1/np.sqrt(d),(d,D)),b=np.zeros(D),E=np.zeros((46,D)),P=np.zeros((46,D)),N=np.zeros((46,D)),bias=np.zeros(1))
 for k in range(43):p['E'][k,k]=1.5
 p['E'][43,0]=p['E'][44,0]=1.5
 if prior is not None:
  assert prior['out.weight'].shape==(43,d);p['A']=prior['out.weight'].T.astype(float)/2.;p['b']=prior['out.bias'].astype(float)/2.
 return p
def score(x,path,p,kind='path',grad=False):
 prev,cur,nxt=context_indices(path,43);T=len(x)
 if kind=='path'and T<len(cur):return -12.,None,None
 a=np.tanh(x@p['A']+p['b']);e=np.tanh(p['E'][cur]+.5*(p['P'][prev]+p['N'][nxt]));s=(a@e.T)*3.
 fn=bag_score if kind=='bag'else monotone_score
 if not grad:return 4*fn(s,False)+float(p['bias'][0]),None,None
 val,g=fn(s,True);g*=12.
 da=(g@e)*(1-a*a);de=(g.T@a)*(1-e*e)
 G={k:np.zeros_like(v)for k,v in p.items()};G['A']=x.T@da;G['b']=da.sum(0);G['bias'][0]=1.
 np.add.at(G['E'],cur,de);np.add.at(G['P'],prev,.5*de);np.add.at(G['N'],nxt,.5*de)
 return 4*val+float(p['bias'][0]),G,da@p['A'].T
