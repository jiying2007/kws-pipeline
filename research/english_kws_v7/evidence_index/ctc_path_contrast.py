"""Exact CTC state occupancy and a symmetric one-token contrast diagnostic.
Not phonetic boundaries or truth: alignments are conditioned on supplied paths."""
import numpy as np

def normalize(logp):
    a=np.asarray(logp,dtype=np.float64)
    if a.ndim!=2 or not len(a) or a.shape[1]<2 or not np.isfinite(a).all():raise ValueError("invalid logits")
    return a-np.logaddexp.reduce(a,axis=1,keepdims=True)

def exact_states(logp, tokens):
    lp=normalize(logp);y=np.asarray(tokens)
    if y.ndim!=1 or not len(y) or not np.issubdtype(y.dtype,np.integer) or np.any((y<=0)|(y>=lp.shape[1])):raise ValueError("invalid nonblank path")
    z=np.zeros(len(y)*2+1,np.int64);z[1::2]=y
    s=len(z);t=len(lp);skip=np.zeros(s,bool);skip[2:]=(z[2:]!=0)&(z[2:]!=z[:-2])
    a=np.full((t,s),-np.inf);a[0,:2]=lp[0,z[:2]]
    for i in range(1,t):
        a[i]=a[i-1]
        a[i,1:]=np.logaddexp(a[i,1:],a[i-1,:-1])
        a[i,2:]=np.logaddexp(a[i,2:],np.where(skip[2:],a[i-1,:-2],-np.inf))
        a[i]+=lp[i,z]
    logz=float(np.logaddexp(a[-1,-1],a[-1,-2]))
    if not np.isfinite(logz):return logz,None
    b=np.full((t,s),-np.inf);b[-1,-2:]=0
    for i in range(t-2,-1,-1):
        q=b[i+1]+lp[i+1,z];b[i]=q
        b[i,:-1]=np.logaddexp(b[i,:-1],q[1:])
        b[i,:-2]=np.logaddexp(b[i,:-2],np.where(skip[2:],q[2:],-np.inf))
    occ=np.exp(a+b-logz)
    if np.max(np.abs(occ.sum(1)-1))>1e-7:raise ValueError("state posterior normalization")
    return logz,occ

def one_token_contrast(logp,target,foil):
    a=tuple(target);b=tuple(foil)
    ii=[i for i,(x,y) in enumerate(zip(a,b))if x!=y]
    if len(a)!=len(b) or len(ii)!=1:raise ValueError("exact one-token replacement required")
    i=ii[0];x=normalize(logp);u,oa=exact_states(x,a);v,ob=exact_states(x,b)
    if oa is None or ob is None:return None
    # Two alignment-conditioned occupancies; normalize independently so duration doesn't weight the contrast.
    s=2*i+1;pa=oa[:,s];pb=ob[:,s];pa/=pa.sum();pb/=pb.sum();w=.5*(pa+pb)
    odds=x[:,a[i]]-x[:,b[i]]
    # Equal state graph topology required to interpret the path swap; report when repeats differ.
    topology=all((a[j]==a[j-1])==(b[j]==b[j-1])for j in range(1,len(a)))
    return dict(exact_logp=u,foil_logp=v,sequence_margin=u-v,local_target=float(pa@odds),local_foil=float(pb@odds),local_symmetric=float(w@odds),overlap=float(np.minimum(pa,pb).sum()),target_center=float(pa@np.arange(len(x))),foil_center=float(pb@np.arange(len(x))),same_topology=bool(topology),target_peak=int(np.argmax(pa)),foil_peak=int(np.argmax(pb)),token_index=i)

def optional_leading_boundary_logmass(logp,tokens,boundary):
    """Sum exact probabilities of two disjoint paths, no arbitrary token removal."""
    y=tuple(tokens)
    if type(boundary)is not int or boundary<=0 or not y or boundary in y:raise ValueError("invalid leading marker")
    a,_=exact_states(logp,y);b,_=exact_states(logp,(boundary,)+y)
    return float(np.logaddexp(a,b))
