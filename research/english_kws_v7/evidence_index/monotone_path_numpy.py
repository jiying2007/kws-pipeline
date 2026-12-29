"""Independent NumPy oracle for bounded monotone one-emission-per-token alignment."""
import numpy as np
def monotone_path_score(sim,max_gap=16,gap_penalty=.03):
    a=np.asarray(sim,float)
    if a.ndim!=2 or not len(a) or not a.shape[1] or not np.isfinite(a).all()or max_gap<1 or gap_penalty<0:raise ValueError('invalid alignment input')
    T,L=a.shape;s=a[:,0].copy()
    for i in range(1,L):
        v=np.full(T,-np.inf)
        for t in range(1,T):
            u=np.arange(max(0,t-max_gap),t);v[t]=a[t,i]+max(s[u]-gap_penalty*(t-u-1))
        s=v
    return float(np.max(s)/L)
