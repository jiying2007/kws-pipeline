"""Fixed-dimensional, query-conditioned complete/partial CTC evidence.
The injected mass function must return recent exact-substring probability;
no labels, future audio, query spelling, or model-specific identities enter.
"""
import numpy as np
def proposal_features(lp,queries,mass,scale95,scale_max):
    p=np.asarray(lp,np.float32);q=[np.asarray(x,np.uint16)for x in queries];b=np.asarray(scale95,float);c=np.asarray(scale_max,float)
    if p.ndim!=2 or len(p)==0 or not np.isfinite(p).all()or len(q)%2 or len(q)==0 or any(len(z)<2 or np.any(z==0)or np.any(z>=p.shape[1])for z in q)or b.shape!=(len(q),)or c.shape!=b.shape or not np.isfinite(b).all()or not np.isfinite(c).all()or np.any(b<=0)or np.any(c<=0):raise ValueError('invalid evidence')
    full=np.array([mass(p,z,24)for z in q]);f=[]
    for i,z in enumerate(q):
        a=full[i];pr=mass(p,z[:-1],24);su=mass(p,z[1:],24);alltime=mass(p,z,len(p));near=mass(p,z,min(12,len(p)))
        values=np.array([a,pr,su,alltime,near,full[i^1]],float)
        if not np.isfinite(values).all() or np.any(values<0)or np.any(values>1+1e-6):raise ValueError('invalid CTC mass')
        l=np.log(np.maximum(values,1e-18));peak=np.max(p[-24:,z],axis=0)
        f.append([l[0],l[0]/len(z),np.log1p(a/b[i]),np.log1p(a/c[i]),l[0]-l[1],l[0]-l[2],l[0]-l[3],l[4]-l[0],l[0]-l[5],float(peak.mean()),float(peak.min()),float(p[-24:,0].mean()),float(len(z))])
    return np.asarray(f,np.float32),full
