"""Reference assisted monotone timing transfer, not independent phone labels."""
import numpy as np

def dtw_timing(src,dst,src_times,dst_times,query_time):
    """Map reference center to median of matched destination times.

    Fixed diagonal-first DTW with per-clip standardized feature vectors.
    All path costs are content distances; no pair label or focal cue enters.
    """
    a=np.asarray(src,dtype=np.float64);b=np.asarray(dst,dtype=np.float64)
    st=np.asarray(src_times,dtype=np.float64);tt=np.asarray(dst_times,dtype=np.float64)
    if (a.ndim!=2 or b.ndim!=2 or not len(a) or not len(b) or a.shape[1]!=b.shape[1]
        or st.shape!=(len(a),) or tt.shape!=(len(b),) or not np.isfinite(a).all() or not np.isfinite(b).all()
        or not np.isfinite(st).all() or not np.isfinite(tt).all() or np.any(np.diff(st)<=0) or np.any(np.diff(tt)<=0)
        or not np.isfinite(query_time) or query_time<st[0] or query_time>st[-1]):
        raise ValueError("invalid timing input")
    def norm(x):return (x-x.mean(0))/np.maximum(x.std(0),1e-4)
    a,b=norm(a),norm(b);N,M=len(a),len(b);cost=np.full((N+1,M+1),np.inf);cost[0,0]=0;trace=np.zeros((N+1,M+1),np.uint8)
    local=np.mean((a[:,None,:]-b[None,:,:])**2,axis=2)
    for i in range(1,N+1):
        for j in range(1,M+1):
            candidates=(cost[i-1,j-1],cost[i-1,j],cost[i,j-1]);k=int(np.argmin(candidates));cost[i,j]=candidates[k]+local[i-1,j-1];trace[i,j]=k
    i,j=N,M;path=[]
    while i and j:
        path.append((i-1,j-1));k=trace[i,j]
        if k==0:i-=1;j-=1
        elif k==1:i-=1
        else:j-=1
    path.reverse();assert i==j==0
    anchor=int(np.argmin(abs(st-query_time)));dest=[tt[j] for i,j in path if i==anchor]
    if not dest:raise ValueError("unmapped frame")
    return float(np.median(dest)),float(cost[N,M]/len(path))
