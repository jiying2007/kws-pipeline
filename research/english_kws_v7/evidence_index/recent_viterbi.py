"""Best collapsed path with a recent first acceptance (diagnostic, not posterior mass).
Exact finite-state Viterbi under the same query occurrence event as C11;
raw labels stay distinct, and accepted suffix is unconstrained.
"""
import numpy as np
def best_recent(logp,query,last=4):
    a=np.asarray(logp,dtype=np.float64);q=tuple(query)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or not q or type(last)is not int or last<1 or any(not isinstance(x,(int,np.integer))or x<=0 or x>=a.shape[1]for x in q):raise ValueError('invalid input')
    T,R=a.shape;M=len(q);a=a-np.logaddexp.reduce(a,axis=1,keepdims=True)
    # compressed KMP alphabet: blank plus exact query labels plus OTHER;
    # Viterbi must keep maximum raw probability, not sum, for OTHER.
    uq=sorted(set(q));mapping={k:i+1 for i,k in enumerate(uq)};z=tuple(mapping[x]for x in q);others=[i for i in range(1,R)if i not in mapping];C=len(uq)+2
    xx=np.full((T,C),-np.inf);xx[:,0]=a[:,0];xx[:,1:1+len(uq)]=a[:,uq]
    if others:xx[:,-1]=np.max(a[:,others],axis=1)
    st=M*C;A=st;N=st+1;dest=np.zeros((M,C),int);hit=np.zeros((M,C),bool)
    for i in range(M):
        for c in range(1,C):
            h=z[:i]+(c,);hit[i,c]=len(h)==M and h==z
            dest[i,c]=max(k for k in range(M)if not k or h[-k:]==z[:k])
    d=np.full(N,-np.inf);d[0]=0;prev=np.full((T,N),-1,int);emit=np.full((T,N),-1,int);completion=np.full(T,-1,int)
    for t in range(T):
        nxt=np.full(N,-np.inf)
        def put(j,v,i,c):
            if v>nxt[j]:nxt[j]=v;prev[t,j]=i;emit[t,j]=c
        for i in range(M):
            row=d[i*C:(i+1)*C];best=int(np.argmax(row))
            put(i*C,row[best]+xx[t,0],i*C+best,0)
            for c in range(1,C):
                put(i*C+c,row[c]+xx[t,c],i*C+c,c)
                v=row.copy();v[c]=-np.inf;k=int(np.argmax(v))
                if hit[i,c] and t>=max(0,T-last):put(A,v[k]+xx[t,c],i*C+k,c)
                else:put(dest[i,c]*C+c,v[k]+xx[t,c],i*C+k,c)
        # Absorbing accepted state: max raw emission for arbitrary suffix.
        c=int(np.argmax(xx[t]));put(A,d[A]+xx[t,c],A,c)
        d=nxt
    if not np.isfinite(d[A]):return None
    cur=A;labels=[];end=None
    for t in range(T-1,-1,-1):
        p=int(prev[t,cur]);c=int(emit[t,cur])
        if p<0:raise RuntimeError('trace')
        if cur==A and p!=A:end=t
        labels.append(c);cur=p
    labels=labels[::-1];seq=[];times=[];old=0
    for t,c in enumerate(labels[:end+1]):
        if c and c!=old:seq.append(c);times.append(t)
        old=c
    if tuple(seq[-M:])!=z:raise RuntimeError('nonmatching trace')
    frames=times[-M:];picks=np.array([a[t,k]for t,k in zip(frames,q)])
    # evidence against the strongest different nonblank label at each onset
    rival=[]
    for t,k in zip(frames,q):
        x=a[t,1:].copy();x[k-1]=-np.inf;rival.append(a[t,k]-max(x))
    return dict(logp=float(d[A]),completion=int(end),frames=frames,token_logp=picks.tolist(),nonblank_margin=rival,weakest=float(min(rival)))
