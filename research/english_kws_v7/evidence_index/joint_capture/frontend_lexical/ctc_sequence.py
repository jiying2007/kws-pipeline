"""Exact CTC collapsed string probability via log-domain forward recursion."""
import numpy as np
def log_probability(logp,target,blank=0):
    a=np.asarray(logp,dtype=np.float64);target=list(target)
    if a.ndim!=2 or len(a)==0 or not 0<=blank<a.shape[1]:raise ValueError("shape/blank")
    if any(c==blank or not 0<=c<a.shape[1]for c in target):raise ValueError("target")
    states=np.full(2*len(target)+1,blank,dtype=int);states[1::2]=target
    v=np.full(len(states),-np.inf);v[0]=a[0,blank]
    if target:v[1]=a[0,target[0]]
    for t in range(1,len(a)):
        u=np.full_like(v,-np.inf)
        for j,s in enumerate(states):
            z=v[j]
            if j:z=np.logaddexp(z,v[j-1])
            if j>1 and s!=blank and s!=states[j-2]:z=np.logaddexp(z,v[j-2])
            u[j]=z+a[t,s]
        v=u
    return float(v[0]if not target else np.logaddexp(v[-1],v[-2]))
