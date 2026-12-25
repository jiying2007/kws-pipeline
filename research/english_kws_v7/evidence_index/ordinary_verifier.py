"""Train-only small query verification readouts. Weak text labels are not truth."""
import numpy as np
from numpy_native_trainability import sigmoid

def fit_ridge_phone(x,y,classes,reg=1.):
    x=np.asarray(x,float);y=np.asarray(y)
    if x.ndim!=2 or len(x)<2 or y.shape!=(len(x),) or not np.isfinite(x).all() or np.any(y<1) or np.any(y>=classes) or reg<=0:
        raise ValueError('invalid phone fit')
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-4);z=np.c_[(x-mu)/sd,np.ones(len(x))]
    R=np.eye(z.shape[1])*reg;R[-1,-1]=0
    target=np.eye(classes)[y];w=np.linalg.solve(z.T@z+R,z.T@target);seen=np.bincount(y,minlength=classes)>0
    return mu,sd,w,seen

def phone_compatibility(x,y,model):
    mu,sd,w,seen=model;x=np.asarray(x,float);y=np.asarray(y)
    if x.ndim!=2 or y.shape!=(len(x),) or np.any(y<1) or np.any(y>=len(seen)) or not np.isfinite(x).all():raise ValueError('bad compatibility')
    if seen.sum()<2:raise ValueError('insufficient fitted phone identities')
    z=np.c_[(x-mu)/sd,np.ones(len(x))]@w
    others=np.where(seen[None,:],z,-np.inf)
    others[np.arange(len(y)),y]=-np.inf
    v=z[np.arange(len(y)),y]-others.max(1)
    # Unknown identity is a separate explicit support feature, not forced true.
    v=np.where(seen[y],v,0.)
    return v,seen[y]

def fit_balanced_logistic(x,y,reg=.01,steps=25):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=2 or y.shape!=(len(x),) or not np.isfinite(x).all() or set(y)!={0.,1.} or reg<=0 or steps<1:raise ValueError('invalid binary fit')
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-4);z=np.c_[(x-mu)/sd,np.ones(len(x))]
    weight=np.where(y==1,.5/y.sum(),.5/(len(y)-y.sum()))
    R=np.eye(z.shape[1])*reg;R[-1,-1]=0;w=np.zeros(z.shape[1]);loss=[]
    for _ in range(steps):
        a=z@w;p=sigmoid(a);value=float(np.sum(weight*(np.logaddexp(0,a)-y*a))+.5*w@R@w);loss.append(value)
        H=z.T@((weight*p*(1-p))[:,None]*z)+R
        g=z.T@(weight*(p-y))+R@w
        d=np.linalg.solve(H+1e-12*np.eye(len(w)),g)
        # Armijo-like monotone line search, no held data.
        rate=1.
        for _ in range(25):
            v=w-rate*d;b=z@v;new=float(np.sum(weight*(np.logaddexp(0,b)-y*b))+.5*v@R@v)
            if new<=value+1e-14:break
            rate*=.5
        w=v
        if np.linalg.norm(rate*d)<1e-9:break
    return mu,sd,w,np.array(loss)

def logistic_score(x,model):
    mu,sd,w,_=model;x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=len(mu) or not np.isfinite(x).all():raise ValueError('invalid score examples')
    return np.c_[(x-mu)/sd,np.ones(len(x))]@w

def query_vector(h,phones,mu,sd,classes,shuffle=None):
    """Phone-conditioned acoustic moments; no keyword identity or model ID.
    First half/all and latter half features are separate to test prefix bias.
    """
    h=np.asarray(h,float);y=np.asarray(phones,dtype=int)
    if h.ndim!=2 or len(h)!=len(y) or not len(y) or not np.isfinite(h).all() or np.any((y<1)|(y>=classes)):raise ValueError('bad query position data')
    z=(h-mu)/sd;z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    if shuffle is not None:
        sh=np.asarray(shuffle,dtype=int)
        if sorted(sh.tolist())!=list(range(len(y))):raise ValueError('bad control permutation')
        y=y[sh]
    a=np.zeros((classes,z.shape[1]));b=np.zeros_like(a)
    np.add.at(a,y,z/len(y))
    mid=min(max(1,len(y)//2),len(y)-1);np.add.at(b,y[mid:],z[mid:]/len(y[mid:]))
    return np.r_[a.ravel(),b.ravel()]

def fit_direct_linear(x,y,reg=.01,steps=160,lr=.03):
    """Small predeclared full-batch Adam fit on sparse phone-acoustic moments.
    No adapting feature scales to held data; balanced positive/negative objective.
    """
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    if x.ndim!=2 or y.shape!=(len(x),) or set(y)!={0.,1.} or not np.isfinite(x).all() or reg<=0 or steps<1 or lr<=0:raise ValueError('invalid direct fit')
    z=np.c_[x,np.ones(len(x))];w=np.zeros(z.shape[1]);m=w.copy();v=w.copy();r=np.ones(len(w))*reg;r[-1]=0
    a=np.where(y==1,.5/y.sum(),.5/(len(y)-y.sum()));curve=[]
    for t in range(1,steps+1):
        s=z@w;p=sigmoid(s);g=z.T@(a*(p-y))+r*w
        m=.9*m+.1*g;v=.999*v+.001*g*g
        w-=lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        if t==1 or t%40==0:curve.append(float(np.sum(a*(np.logaddexp(0,s)-y*s))+.5*np.sum(r*w*w)))
    return w,np.array(curve)

def direct_score(x,w):
    x=np.asarray(x,float);w=np.asarray(w,float)
    if x.ndim!=2 or x.shape[1]+1!=len(w) or not np.isfinite(x).all() or not np.isfinite(w).all():raise ValueError('bad direct readout')
    return x@w[:-1]+w[-1]

def query_position_features(logp,hidden,paths,endpoint_logmass):
    """Fixed-span reference-conditioned features; return None on unreachable.
    Alignment only proposes positions; it is not independent acoustic evidence.
    """
    from discriminative_ctc import contract_log_mass_per_tick
    from position_contrast import position_weights
    p=np.asarray(logp,float);h=np.asarray(hidden,float)
    if p.ndim!=2 or h.ndim!=2 or len(p)!=len(h) or not np.isfinite(h).all():
        raise ValueError('bad fixed span')
    if not np.isfinite(endpoint_logmass):return None
    avail=[]
    for y in paths:
        s=contract_log_mass_per_tick(p,[y])
        if np.isfinite(s):avail.append((s,tuple(y)))
    if not avail:return None
    _,y=max(avail,key=lambda z:(z[0],z[1]));y=list(y)
    w=position_weights(p,y);v=(w*p[:,y]).sum(0);hh=w.T@h;mid=max(1,len(y)//2)
    stat=[endpoint_logmass/len(y),v.mean(),v.min(),v[mid:].mean() if mid<len(y) else v[-1],v[mid:].min() if mid<len(y) else v[-1],float(np.exp(p[:,0]).mean()),len(p)/len(y),len(y)]
    return {'path':y,'vec':hh,'stat':np.array(stat,dtype=float)}

def fixed_position_score(logp,path,alignment,temperature=None):
    """Mean or normalized smooth-min log support with *fixed* alignment.
    Returns exact gradient wrt logits, not alignment gradients or phonetic truth.
    """
    p=np.asarray(logp,float);w=np.asarray(alignment,float);y=np.asarray(path,dtype=int)
    if p.ndim!=2 or y.ndim!=1 or not len(y) or w.shape!=(len(p),len(y)) or np.any((y<1)|(y>=p.shape[1])) or not np.isfinite(p).all() or not np.isfinite(w).all() or np.any(w<0) or not np.allclose(w.sum(0),1,atol=1e-8):raise ValueError('bad fixed alignment')
    v=(w*p[:,y]).sum(0)
    if temperature is None:a=np.full(len(y),1/len(y));s=float(v.mean())
    else:
        if temperature<=0 or not np.isfinite(temperature):raise ValueError('bad temperature')
        z=-v/temperature;g=np.logaddexp.reduce(z);a=np.exp(z-g);s=float(-temperature*(g-np.log(len(y))))
    d=np.zeros_like(p)
    for j,k in enumerate(y):d[:,k]+=w[:,j]*a[j]
    return s,d-np.exp(p)*d.sum(1,keepdims=True)

def position_margin_loss(logp,positive,negative,temperature=None,margin=.5):
    """Softplus (margin + negative - positive), same fixed acoustic span."""
    if not np.isfinite(margin) or margin<0:raise ValueError('bad position margin')
    u,du=fixed_position_score(logp,*positive,temperature)
    v,dv=fixed_position_score(logp,*negative,temperature)
    z=margin+v-u
    return float(np.logaddexp(0,z)),float(sigmoid(z))*(dv-du)
