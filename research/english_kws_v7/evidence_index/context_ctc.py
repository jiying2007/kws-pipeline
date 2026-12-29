"""Exact CTC contextual path mass with occurrence-specific time support.
The physical bracket is external; scoring does not discover or validate it.
A missing suffix is marginalized over predeclared completed-phone prefixes.
"""
import numpy as np

def masked_ctc(logp, labels, spans=None):
    x=np.asarray(logp,float);q=np.asarray(labels,int)
    if x.ndim!=2 or not np.isfinite(x).all() or np.any(q<=0) or np.any(q>=x.shape[1]):raise ValueError("invalid emissions")
    T,C=x.shape
    if not len(q):return float(x[:,0].sum())
    if spans is None:spans=[(0,T)]*len(q)
    if len(spans)!=len(q) or any(not 0<=a<=b<=T for a,b in spans):raise ValueError("invalid support")
    z=np.zeros(2*len(q)+1,int);z[1::2]=q
    allowed=np.ones((T,len(z)),bool)
    for j,(a,b) in enumerate(spans):
        allowed[:a,2*j+1]=False;allowed[b:,2*j+1]=False
    prev=np.full(len(z),-np.inf);prev[0]=0
    skip=(z!=0)&(np.arange(len(z))>=2)&(z!=np.roll(z,2))
    for t in range(T):
        a=np.r_[-np.inf,prev[:-1]];b=np.where(skip,np.r_[-np.inf,-np.inf,prev[:-2]],-np.inf)
        prev=np.where(allowed[t],np.logaddexp(np.logaddexp(prev,a),b)+x[t,z],-np.inf)
    return float(np.logaddexp(prev[-1],prev[-2]))

def context_roles(x, clocks, bracket, prefix, roles, suffix, slack=0):
    """prefix and suffix are sequences of token tuples, one tuple per phone.
    Each role is a sequence of variant token tuples. Suffix completion is
    union over exact completed-phone prefixes, no partial token fabrication.
    All distinct full sequences counted once; role alias is ineligible.
    Prefix/word/suffix masks optionally constrain *all* nonblank phone states.
    Blank may occur anywhere. Bounds are nominal clock positions, not RF.
    """
    x=np.asarray(x,float);c=np.asarray(clocks,int)
    if c.shape!=(len(x),) or len(c)<1 or np.any(c[1:]<=c[:-1]):raise ValueError("clock")
    if bracket is None:
        lo,hi,pe,ss=0,len(c),len(c),0
    else:
        a,b=bracket
        if not 0<=a<b or slack<0:raise ValueError("bracket")
        lo=int(np.searchsorted(c,a-slack));hi=int(np.searchsorted(c,b+slack,side='right'));pe=int(np.searchsorted(c,a+slack,side='right'));ss=int(np.searchsorted(c,b-slack))
    pre=tuple(v for p in prefix for v in p);post=[()]
    for k in range(1,len(suffix)+1):post.append(tuple(v for p in suffix[:k]for v in p))
    seen=set();out=[]
    for role in roles:
        paths={}
        for w in map(tuple,role):
            for tail in post:
                q=pre+w+tail
                support=[(0,pe)]*len(pre)+[(lo,hi)]*len(w)+[(ss,len(c))]*len(tail)
                if q in paths and paths[q]!=support:return None
                paths[q]=support
        if not paths or seen.intersection(paths):return None
        seen.update(paths)
        mass=np.array([masked_ctc(x,p,s)for p,s in paths.items()])
        if not np.isfinite(mass).any():return None
        out.append(float(np.logaddexp.reduce(mass)-np.log(len(mass))))
    return np.array(out)

def viterbi_occurrences(logp, labels):
    """Exact unmasked Viterbi CTC path; return state path and token spans.
    A state is an occurrence, not just its token ID. No boundary truth claim.
    """
    x=np.asarray(logp,float);q=np.asarray(labels,int)
    if x.ndim!=2 or not np.isfinite(x).all() or np.any(q<=0) or np.any(q>=x.shape[1]):raise ValueError("bad emissions")
    T=len(x);z=np.zeros(2*len(q)+1,int);z[1::2]=q;S=len(z)
    if T==0:return None
    prev=np.full(S,-np.inf);prev[0]=0
    bk=np.full((T,S),-1,int)
    for t in range(T):
        nxt=np.full(S,-np.inf)
        for j in range(S):
            p=[j]+([j-1]if j>=1 else[])+([j-2]if j>=2 and z[j]!=0 and z[j]!=z[j-2]else[])
            k=max(p,key=lambda i:prev[i]);nxt[j]=prev[k]+x[t,z[j]];bk[t,j]=k
        prev=nxt
    end=max([S-1]+([S-2]if S>1 else []),key=lambda j:prev[j])
    if not np.isfinite(prev[end]):return None
    score=float(prev[end]);path=np.empty(T,int)
    for t in range(T-1,-1,-1):path[t]=end;end=bk[t,end]
    spans=[]
    for j in range(len(q)):
        k=np.flatnonzero(path==2*j+1)
        if not len(k):raise RuntimeError("reachable occurrence missing")
        spans.append((int(k[0]),int(k[-1]+1)))
    return score,path,spans
