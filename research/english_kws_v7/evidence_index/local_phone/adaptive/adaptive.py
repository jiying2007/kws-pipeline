"""TRAIN-only full-dictionary screening with certified threshold bound."""
import numpy as np,math,collections
from ownership import stream_grid
from background import free_windows
CUT=math.log(.06)
def batch_grid(z,queries,ends):
    q=np.asarray(queries,dtype=np.int64);u=q.shape[1];Q=len(q)
    out=np.full((Q,len(ends),4),-1e6)
    for k,m in enumerate((4,6,8,10)):
        n=m*u;ix=np.flatnonzero(ends>=n)
        if not len(ix):continue
        w=z[ends[ix,None]-n+np.arange(n)]
        # E,T,Q,U -> Q,E,T,U; each query independently normalized
        x=np.take(w,q,axis=2).transpose(2,0,1,3)
        c=np.concatenate([np.zeros((Q,len(ix),1,u)),np.cumsum(x,axis=2)],2)
        v=c[:,:,:,0].copy();v[:,:,0]=-np.inf
        for j in range(1,u):
            a=c[:,:,:,j]
            v=a+np.concatenate([np.full((Q,len(ix),1),-np.inf),np.logaddexp.accumulate(v[:,:,:-1]-a[:,:,:-1],axis=2)],2)
            v[:,:,:j+1]=-np.inf
        out[:,ix,k]=(v[:,:,-1]-math.log(math.comb(n-1,u-1)))/n
    return out
from fast_grid import batch_grid as fast_grid
def mine(z,ends,bank,limit,cache,cut=CUT):
    groups=collections.defaultdict(list)
    for w in bank:groups[len(w)].append(w)
    candidates=[];cells=0;partitions=0
    for u,qs in groups.items():
        for a in range(0,len(qs),32):
            qq=qs[a:a+32];g=fast_grid(z,qq,ends);cells+=g.size
            bins=g.argmax(2);raw=g.max(2)
            for i,j in zip(*np.nonzero(raw>=cut)):
                n=(4,6,8,10)[bins[i,j]]*u;e=int(ends[j]);candidates.append((float(raw[i,j]),qq[i],e,n))
    winners={}
    for raw,w,e,n in sorted(candidates,key=lambda x:(-x[0],x[1],x[2])):
        if len(winners)>=limit and raw<sorted((x[0]for x in winners.values()),reverse=True)[limit-1]:break
        key=(e,n,len(w))
        if key not in cache:cache[key]=free_windows(z,np.array([e]),n,len(w))[0];partitions+=1
        score=raw+min(0.,raw-cache[key])*n/len(w)
        if score<cut:continue
        v=(score,e,n)
        if w not in winners or (score,-e)>(winners[w][0],-winners[w][1]):winners[w]=v
    return sorted(winners.items(),key=lambda k:(-k[1][0],k[0],k[1][1]))[:limit],dict(screen_cells=cells,screen_partitions=partitions,screen_survivors=len(candidates))
