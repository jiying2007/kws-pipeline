"""Differentiable four-event CTC completion partition.

Completion must be in the last N *real* raw frames. Prefix and raw repeat state
survive the cutoff. A/B completion flags are independent and absorbing only
within that horizon. Padded frames are exact no-ops. Float64 probability flow
with positive additive sums; no cancellation, clipping or fabricated negatives.
"""
import numpy as np
import torch

def _prepare(pairs, raw):
    if not pairs or any(len(pair)!=2 for pair in pairs):
        raise ValueError("need two queries per row")
    if any(not q or any(not isinstance(k,(int,np.integer)) or not 0<k<raw for k in q)
           for pair in pairs for q in pair):
        raise ValueError("bad query")
    B=len(pairs); M=max(len(a) for a,b in pairs); N=max(len(b) for a,b in pairs)
    C=max(len(set(a)|set(b)) for a,b in pairs)+2
    # Flatten (flag, prefix A, prefix B, previous raw symbol).
    S=M*N; mp=np.full((B,raw),C-1,np.int64);mp[:,0]=0
    dst0=np.zeros((B,4,S,C-1),np.int64);dst1=dst0.copy()
    for i,(a,b) in enumerate(pairs):
        symbols=sorted(set(a)|set(b));lut={k:j+1 for j,k in enumerate(symbols)}
        for k,j in lut.items():mp[i,k]=j
        a=tuple(lut[k]for k in a);b=tuple(lut[k]for k in b)
        def next_prefix(q,s,k):
            z=q[:s]+(k,)
            hit=len(z)>=len(q)and z[-len(q):]==q
            nxt=max(j for j in range(len(q))if j==0 or (j<=len(z)and z[-j:]==q[:j]))
            return nxt,hit
        for x in range(M):
            for y in range(N):
                for k in range(1,C):
                    u,h=next_prefix(a,min(x,len(a)-1),k)
                    v,g=next_prefix(b,min(y,len(b)-1),k)
                    for f in range(4):
                        dst0[i,f,x*N+y,k-1]=((f*S+u*N+v)*C+k)
                        dst1[i,f,x*N+y,k-1]=(((f|int(h)|2*int(g))*S+u*N+v)*C+k)
    return mp,dst0.reshape(B,-1),dst1.reshape(B,-1),M,N,C

def recent_partition(logits,lengths,pairs,last_frames=24):
    if logits.ndim!=3 or logits.shape[0]==0 or logits.shape[1]==0 or logits.shape[2]<2 or not torch.isfinite(logits).all():
        raise ValueError("bad emissions")
    B,T,R=logits.shape
    if len(pairs)!=B or len(lengths)!=B or not isinstance(last_frames,int)or last_frames<1:
        raise ValueError("bad batch or horizon")
    l=torch.as_tensor(lengths,device=logits.device)
    if l.is_floating_point() or torch.any((l<1)|(l>T)):
        raise ValueError("bad lengths")
    rm,d0,d1,M,N,C=_prepare(pairs,R);S=M*N
    rm=torch.as_tensor(rm,device=logits.device);d0=torch.as_tensor(d0,device=logits.device);d1=torch.as_tensor(d1,device=logits.device)
    # Merge only labels outside both queries. They reset both partial prefixes;
    # merging never creates a query completion even when distinct labels repeat.
    p=logits.to(torch.float64).softmax(-1)
    p=torch.zeros((B,T,C),device=p.device,dtype=p.dtype).scatter_add(2,rm[:,None,:].expand(B,T,R),p)
    D=torch.zeros((B,4,S,C),device=p.device,dtype=p.dtype);D[:,0,0,0]=1
    cutoff=(l-last_frames).clamp_min(0)
    for t in range(T):
        r=p[:,t]
        total=D.sum(-1)
        base=torch.cat(((total*r[:,None,None,0]).unsqueeze(-1),D[:,:,:,1:]*r[:,None,None,1:]),-1)
        left=D.cumsum(-1)[:,:,:,:-1]
        right=torch.cat((D[:,:,:,2:].flip(-1).cumsum(-1).flip(-1),torch.zeros_like(D[:,:,:,:1])),-1)
        delta=(left+right)*r[:,None,None,1:]
        dst=torch.where((t>=cutoff)[:,None],d1,d0)
        n=base.reshape(B,-1).scatter_add(1,dst,delta.reshape(B,-1)).reshape(B,4,S,C)
        D=torch.where((t<l)[:,None,None,None],n,D)
    return D.sum((2,3))

def event_nll(partition,allowed):
    """Negative log of accepted union for partially-known labels.
    Abstain (all four allowed) is zero; impossible events are explicit errors.
    """
    allow=torch.as_tensor(allowed,device=partition.device)
    if partition.ndim!=2 or partition.shape[1]!=4 or allow.shape!=partition.shape or allow.dtype!=torch.bool:
        raise ValueError("bad allowed event mask")
    if not torch.isfinite(partition).all() or torch.any(partition<0) or torch.any((partition.sum(1)-1).abs()>1e-9):
        raise ValueError("invalid partition")
    mass=(partition*allow).sum(1)
    if torch.any(mass<=0):raise ValueError("unreachable allowed event")
    return torch.where(allow.all(1),torch.zeros_like(mass),-mass.log())
