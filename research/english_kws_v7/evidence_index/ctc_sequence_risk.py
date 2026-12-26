"""Finite N-best CTC sequence-risk diagnostics and exact gradients.

Every emitted sequence has disjoint CTC path probability. The finite-set risk
is conditional on explicitly enumerated hypotheses, not exact global edit risk.
No text/target information is used by the open minimum-risk decoder.
"""
import math
import numpy as np
from numpy_native_trainability import ctc_loss_gradient

def _validate(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=2 or len(p)<1 or p.shape[1]<2 or not np.isfinite(p).all() or not np.allclose(np.logaddexp.reduce(p,axis=1),0,atol=1e-5,rtol=0):raise ValueError('invalid normalized posterior')
    return p

def _logadd(a,b):
    if a==-math.inf:return b
    if b==-math.inf:return a
    x,y=(a,b)if a>=b else(b,a)
    return x+math.log1p(math.exp(y-x))

def nbest(p,width=32):
    """Full-alphabet CTC prefix beam, deterministic ties; pruning approximate."""
    a=_validate(p)
    if not isinstance(width,int)or width<1:raise ValueError('invalid beam width')
    neg=-math.inf;bm={(): (0.,neg)}
    for row in a.tolist():
        nxt={}
        for y,(pb,pn)in bm.items():
            total=_logadd(pb,pn);u,v=nxt.get(y,(neg,neg));nxt[y]=(_logadd(u,total+row[0]),v)
            last=y[-1]if y else -1
            for k in range(1,len(row)):
                if k==last:
                    u,v=nxt.get(y,(neg,neg));nxt[y]=(u,_logadd(v,pn+row[k]));z=pb+row[k]
                else:z=total+row[k]
                if z==neg:continue
                q=y+(k,);u,v=nxt.get(q,(neg,neg));nxt[q]=(u,_logadd(v,z))
        bm=dict(sorted(nxt.items(),key=lambda z:(-_logadd(*z[1]),z[0]))[:width])
    return [q for q in bm if math.isfinite(_logadd(*bm[q]))]

def log_mass(p,y):
    p=_validate(p);y=tuple(y)
    if any(not isinstance(k,(int,np.integer))or not 0<k<p.shape[1]for k in y):raise ValueError('invalid hypothesis')
    if not y:return float(p[:,0].sum())
    if len(p)<len(y)+sum(a==b for a,b in zip(y,y[1:])):return -np.inf
    lab=np.zeros(2*len(y)+1,int);lab[1::2]=y;skip=np.zeros(len(lab),bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    a=np.full(len(lab),-np.inf);a[:2]=p[0,lab[:2]]
    for row in p[1:]:a=row[lab]+np.logaddexp(np.logaddexp(a,np.r_[-np.inf,a[:-1]]),np.where(skip,np.r_[-np.inf,-np.inf,a[:-2]],-np.inf))
    return float(np.logaddexp(a[-1],a[-2]))

def edit_ops(pred,ref):
    """Fixed deterministic optimal edit script counts (substitution, deletion, insertion)."""
    a=tuple(ref);b=tuple(pred);n=len(a);m=len(b)
    D=np.zeros((n+1,m+1),np.int64);D[:,0]=np.arange(n+1);D[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):D[i,j]=min(D[i-1,j-1]+(a[i-1]!=b[j-1]),D[i-1,j]+1,D[i,j-1]+1)
    i,j=n,m;S=R=I=0
    while i or j:
        if i and j and D[i,j]==D[i-1,j-1]+(a[i-1]!=b[j-1]):S+=int(a[i-1]!=b[j-1]);i-=1;j-=1
        elif i and D[i,j]==D[i-1,j]+1:R+=1;i-=1
        else:I+=1;j-=1
    return S,R,I

def edit_distance(pred,ref):
    a,b=tuple(pred),tuple(ref)
    if len(a)<len(b):a,b=b,a
    row=list(range(len(b)+1))
    for x in a:
        cur=[row[0]+1]
        for j,y in enumerate(b):cur.append(min(row[j+1]+1,cur[-1]+1,row[j]+(x!=y)))
        row=cur
    return row[-1]

def nearest(pred,refs):
    if not refs or len(set(map(tuple,refs)))!=len(refs):raise ValueError('empty or duplicate reference set')
    dist,y=min((edit_distance(pred,y),tuple(y))for y in refs)
    return dist,y,edit_ops(pred,y)

def rescored(p,hypotheses):
    p=_validate(p);hs=[tuple(y)for y in hypotheses]
    if not hs or len(set(hs))!=len(hs):raise ValueError('invalid finite hypothesis set')
    a=np.array([log_mass(p,y)for y in hs]);ok=np.isfinite(a)
    if not ok.any():raise ValueError('no reachable hypothesis')
    hs=[y for y,b in zip(hs,ok)if b];a=a[ok]
    mass=float(np.logaddexp.reduce(a))
    if mass>1e-8:raise ValueError('overlapping hypothesis mass')
    return hs,a,np.exp(a-mass),mass

def decode_open(p,width=32):
    hs,a,w,mass=rescored(p,nbest(p,width))
    map_idx=int(np.argmax(a))
    dist=np.zeros((len(hs),len(hs)),dtype=float)
    for i,y in enumerate(hs):
        for j in range(i):dist[i,j]=dist[j,i]=edit_distance(y,hs[j])
    risks=dist@w
    # exact deterministic tie-break by MAP then lexicographic order
    mbr=min(range(len(hs)),key=lambda i:(risks[i],-a[i],hs[i]))
    return dict(hypotheses=hs,masses=a,posterior=w,covered_log_mass=mass,map=hs[map_idx],mbr=hs[mbr])

def finite_risk_gradient(p,hypotheses,refs,kind='edit'):
    """Exact conditional finite-set risk and gradient w.r.t. logits.

    Caller freezes the candidate set. Unreachable paths carry zero mass; all
    distinct reachable reference variants must be included. Empty hypothesis
    has exact blank-only likelihood. Candidate deduplication is mandatory.
    """
    p=_validate(p);hs=[tuple(y)for y in hypotheses]
    if not hs or len(set(hs))!=len(hs):raise ValueError('invalid finite hypothesis set')
    rr=[tuple(y)for y in refs]
    if not rr or len(set(rr))!=len(rr)or not all(len(y)for y in rr)or kind not in ('edit','exact'):raise ValueError('incomplete or invalid reference support')
    def reachable(y):
        if any(not isinstance(k,(int,np.integer))or not 0<k<p.shape[1]for k in y):raise ValueError('invalid hypothesis')
        return len(p)>=len(y)+sum(a==b for a,b in zip(y,y[1:]))
    keep=[y for y in hs if reachable(y)]
    if not keep or any(reachable(y)and y not in keep for y in rr):raise ValueError('incomplete reachable reference support')
    vals=[];grads=[]
    for y in keep:
        if y:l,g=ctc_loss_gradient(p,y);a=-l
        else:a=float(p[:,0].sum());g=np.exp(p);g[:,0]-=1
        vals.append(a);grads.append(g)
    vals=np.array(vals);mass=float(np.logaddexp.reduce(vals))
    if not np.isfinite(mass)or mass>1e-8:raise ValueError('invalid finite candidate mass')
    w=np.exp(vals-mass);n=min(map(len,rr))
    cost=np.array([float(min(edit_distance(y,z)for z in rr)/n)if kind=='edit'else float(y not in rr)for y in keep])
    loss=float(w@cost);d=np.zeros_like(p)
    for wi,ci,g in zip(w,cost,grads):d-=wi*(ci-loss)*g
    if not np.isfinite(d).all():raise ValueError('nonfinite risk gradient')
    return loss,d,mass

def batched_log_mass(p,paths):
    """Exact full-clip CTC mass of distinct equal-length collapsed paths."""
    p=_validate(p);ys=[tuple(y)for y in paths]
    if not ys or len(set(ys))!=len(ys) or len({len(y)for y in ys})!=1:raise ValueError('invalid distinct equal-length batch')
    if any(not isinstance(k,(int,np.integer))or not 0<k<p.shape[1]for y in ys for k in y):raise ValueError('invalid label')
    if len(ys[0])==0:return np.array([p[:,0].sum()])
    Y=np.asarray(ys,int);N,L=Y.shape;S=2*L+1
    lab=np.zeros((N,S),int);lab[:,1::2]=Y
    skip=np.zeros((N,S),bool);skip[:,2:]=(lab[:,2:]!=0)&(lab[:,2:]!=lab[:,:-2])
    a=np.full((N,S),-np.inf);a[:,:2]=p[0,lab[:,:2]]
    for row in p[1:]:
        one=np.pad(a[:,:-1],((0,0),(1,0)),constant_values=-np.inf)
        two=np.pad(a[:,:-2],((0,0),(2,0)),constant_values=-np.inf)
        a=row[lab]+np.logaddexp(np.logaddexp(a,one),np.where(skip,two,-np.inf))
    return np.logaddexp(a[:,-1],a[:,-2])

def one_edit_partition(p,refs):
    """Disjoint exact reference / deletion / insertion / substitution / ambiguous mass.

    Complete declared alternative paths are excluded from all neighbor classes.
    A one-edit output can have multiple types with differing references; count
    it once in ambiguity instead of arbitrarily assigning a category.
    """
    p=_validate(p);R={tuple(y)for y in refs}
    if len(R)!=len(refs)or not R or any(not y for y in R):raise ValueError('bad reference set')
    classes=p.shape[1];types={}
    for y in R:
        if any(not isinstance(k,(int,np.integer)) or not 0<k<classes for k in y):raise ValueError('bad reference label')
        for i in range(len(y)):
            types.setdefault(y[:i]+y[i+1:],set()).add('delete')
            for k in range(1,classes):
                if k!=y[i]:types.setdefault(y[:i]+(k,)+y[i+1:],set()).add('substitute')
        for i in range(len(y)+1):
            for k in range(1,classes):types.setdefault(y[:i]+(k,)+y[i:],set()).add('insert')
    bins={k:[]for k in ('exact','delete','insert','substitute','ambiguous')}
    bins['exact']=sorted(R)
    for y,c in types.items():
        if y not in R:bins[next(iter(c))if len(c)==1 else 'ambiguous'].append(y)
    out={}
    for k,paths in bins.items():
        vals=[]
        for L in sorted({len(y)for y in paths}):
            vals.extend(batched_log_mass(p,[y for y in paths if len(y)==L]))
        out[k]=dict(paths=len(paths),prob=float(np.exp(np.logaddexp.reduce(vals)))if vals else 0.)
    q=sum(x['prob']for x in out.values())
    if q>1+1e-7:raise ValueError('non-disjoint partition probability')
    out['rest']=dict(prob=max(0.,1-q))
    return out

def sampled_path_risk_gradient(p,samples,refs,kind='edit'):
    """Leave-one-out REINFORCE estimator on i.i.d. CTC frame-label samples.

    The score-function expectation estimates full-path risk, not a finite-beam
    conditional risk. The supplied samples must be i.i.d. from p; no target-
    dependent filtering. Unbiased leave-one-out baseline needs ≥2 draws.
    """
    p=_validate(p);s=np.asarray(samples);R=[tuple(y)for y in refs]
    if s.ndim!=2 or s.shape[1]!=len(p)or len(s)<2 or s.dtype.kind not in 'iu' or np.any(s<0)or np.any(s>=p.shape[1])or not R or any(not r for r in R)or len(set(R))!=len(R)or kind not in ('edit','exact'):raise ValueError('invalid sampled risk')
    if any(not isinstance(k,(int,np.integer))or not 0<k<p.shape[1]for y in R for k in y):raise ValueError('invalid reference label')
    n=len(s);ref_len=min(map(len,R));cost=[]
    for a in s:
        q=tuple(int(k)for i,k in enumerate(a)if k and(i==0 or a[i-1]!=k))
        cost.append(float(min(edit_distance(q,y)for y in R)/ref_len)if kind=='edit'else float(q not in R))
    c=np.asarray(cost);coef=(c-c.mean())/(n-1)
    # Sum of baseline-centered weights is zero, so softmax -p term cancels;
    # keep it explicitly for numerical correctness in extreme floating cases.
    d=-coef.sum()*np.exp(p)
    for t in range(len(p)):np.add.at(d[t],s[:,t],coef)
    return float(c.mean()),d

def sample_ctc_paths(p,count,rng):
    a=_validate(p)
    if not isinstance(count,int)or count<2 or not isinstance(rng,np.random.Generator):raise ValueError('invalid sampler')
    cdf=np.cumsum(np.exp(a),axis=1);cdf[:,-1]=1.
    u=rng.random((count,len(a)))
    return np.sum(u[:,:,None]>cdf[None,:,:],axis=2).astype(np.int64)

def edit_distance_bits(pred, ref):
    """Exact unit-cost Levenshtein distance with integer bit-vector DP.

    Python integers support arbitrary pattern lengths. No alphabet restriction,
    no edit-script claim. The original edit_distance remains the scalar oracle.
    """
    a,b=tuple(pred),tuple(ref)
    if len(a)>len(b):a,b=b,a
    if not a:return len(b)
    peq={}
    for i,k in enumerate(a):peq[k]=peq.get(k,0)|(1<<i)
    pv=-1;mv=0;score=len(a);top=1<<(len(a)-1)
    for k in b:
        eq=peq.get(k,0);xv=eq|mv
        xh=(((eq&pv)+pv)^pv)|eq
        ph=mv|~(xh|pv);mh=pv&xh
        if ph&top:score+=1
        elif mh&top:score-=1
        ph=(ph<<1)|1;mh<<=1
        pv=mh|~(xv|ph);mv=ph&xv
    return score

def decode_open_batched(p, width=32):
    """Same N-best, exact masses and finite edit risk as decode_open.

    Rescore equal-length hypotheses together to reduce Python time. Preserve
    original beam order, MAP/MBR ties, full class set, and unreachable handling.
    Does not improve acoustic probability or expand search width.
    """
    from collections import defaultdict
    p=_validate(p);hs=nbest(p,width);groups=defaultdict(list)
    for i,y in enumerate(hs):groups[len(y)].append(i)
    mass_by=np.full(len(hs),-np.inf)
    for ids in groups.values():
        vals=batched_log_mass(p,[hs[i]for i in ids])
        mass_by[ids]=vals
    ok=np.isfinite(mass_by)
    if not ok.any():raise ValueError('no reachable hypothesis')
    hs=[y for y,b in zip(hs,ok)if b];a=mass_by[ok];mass=float(np.logaddexp.reduce(a))
    if mass>1e-8:raise ValueError('overlapping hypothesis mass')
    w=np.exp(a-mass);mi=int(np.argmax(a))
    dist=np.zeros((len(hs),len(hs)),dtype=float)
    for i,y in enumerate(hs):
        for j in range(i):dist[i,j]=dist[j,i]=edit_distance_bits(y,hs[j])
    risks=dist@w;mb=min(range(len(hs)),key=lambda i:(risks[i],-a[i],hs[i]))
    return dict(hypotheses=hs,masses=a,posterior=w,covered_log_mass=mass,map=hs[mi],mbr=hs[mb])
