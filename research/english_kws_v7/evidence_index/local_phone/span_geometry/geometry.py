"""Fixed exterior span, identical per-slot log probability, no calibrated threshold."""
import numpy as np
MODES=('support','midpoint','equal','independent','free')
def midpoint(s):
    s=np.asarray(s,int)
    if not len(s) or np.any(s[:,1]<=s[:,0]) or np.any(s[:-1,1]>s[1:,0]):raise ValueError("invalid supports")
    return np.r_[s[0,0],(s[:-1,1]+s[1:,0])//2,s[-1,1]]
def segment_matrix(lp):
    n=len(lp);p=np.concatenate((np.zeros((1,lp.shape[1])),np.cumsum(lp,axis=0,dtype=np.float64)))
    d=np.arange(n+1)[None,:]-np.arange(n+1)[:,None]
    return np.where(d[:,:,None]>0,(p[None,:,:]-p[:,None,:])/np.maximum(d,1)[:,:,None],-np.inf)
def dp(v,k):
    """v[k,start,end], full span, positive durations; returns sum and path."""
    n=v.shape[1]-1
    if k>n:raise ValueError("infeasible")
    a=np.full(n+1,-np.inf);a[0]=0;backs=[]
    for j in range(k):
        b=a[:,None]+v[j];back=np.argmax(b,axis=0);a=b[back,np.arange(n+1)];backs.append(back)
    z=float(a[n]);end=n;path=[n]
    for back in backs[::-1]:
        end=int(back[end]);path.append(end)
    return z,np.array(path[::-1])
def evaluate(lp,support,qs):
    support=np.asarray(support,int);qs=np.asarray(qs,int);k=qs.shape[1]
    if len(support)!=k:raise ValueError("slot count")
    b=midpoint(support);lo,hi=b[0],b[-1];n=hi-lo;M=segment_matrix(lp[lo:hi])
    eq=(np.arange(k+1)*n)//k
    # independent segmentation: unrestricted phone labels, including blank
    # in proposal competition; final query scores never include blank.
    best=M.max(-1);_,ind=dp(np.broadcast_to(best,(k,n+1,n+1)),k)
    def fixed(l,r):return M[l,r][np.arange(k)[None,:],qs].mean(-1)
    out={'support':fixed(support[:,0]-lo,support[:,1]-lo),'midpoint':fixed(b[:-1]-lo,b[1:]-lo),'equal':fixed(eq[:-1],eq[1:]),'independent':fixed(ind[:-1],ind[1:])}
    paths=[]
    for q in qs:
        z,path=dp(np.moveaxis(M[:,:,q],-1,0),k);paths.append(path);out.setdefault('free',[]).append(z/k)
    out['free']=np.array(out['free'])
    assert np.all(out['free']>=out['midpoint']-1e-8) and np.all(out['free']>=out['independent']-1e-8)
    return out,dict(frames=int(n),gaps=int(n-np.diff(support,axis=1).sum()),ind_error=float(np.abs(ind-(b-lo)).mean()),free_error=float(np.abs(paths[0]-(b-lo)).mean()),bounds=ind.tolist(),free_bounds=paths[0].tolist())
