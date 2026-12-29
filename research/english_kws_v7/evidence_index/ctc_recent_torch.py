"""Differentiable exact literal CTC any-completion mass, preserving raw label state.
Research only. Padded rows do not contribute, and no known carrier bounds are read.
"""
import numpy as np
import torch

def prepare_queries(queries,raw_classes):
    if not queries or any(not q or any(not isinstance(k,(int,np.integer))or not 0<k<raw_classes for k in q)for q in queries):raise ValueError('invalid query')
    B=len(queries);M=max(map(len,queries));C=max(len(set(q))for q in queries)+2
    rawmap=np.full((B,raw_classes),C-1,np.int64);rawmap[:,0]=0;dest=np.zeros((B,M,C-1),np.int64);hit=np.zeros((B,M,C-1),bool)
    for i,rawq in enumerate(queries):
        uq=sorted(set(rawq));mp={k:j+1 for j,k in enumerate(uq)};q=tuple(mp[k]for k in rawq);L=len(q)
        for k,j in mp.items():rawmap[i,k]=j
        for st in range(L):
            for k in range(1,C):
                z=q[:st]+(k,);hit[i,st,k-1]=len(z)>=L and z[-L:]==q
                dest[i,st,k-1]=max(j for j in range(L)if j==0 or(len(z)>=j and z[-j:]==q[:j]))*C+k
        for st in range(L,M):
            for k in range(1,C):dest[i,st,k-1]=k
    return rawmap,dest,hit,M,C

def recent_mass(logp,lengths,queries,last_frames=24):
    if logp.ndim!=3 or len(queries)!=len(logp) or len(lengths)!=len(logp) or last_frames<1:raise ValueError('invalid batch')
    B,T,R=logp.shape;rm,dst,hit,M,C=prepare_queries(queries,R);device=logp.device
    rm=torch.as_tensor(rm,device=device);dst=torch.as_tensor(dst.reshape(B,-1),device=device);hit=torch.as_tensor(hit,device=device)
    p=logp.softmax(-1);p=torch.zeros((B,T,C),device=device,dtype=logp.dtype).scatter_add(2,rm[:,None,:].expand(B,T,R),p)
    l=torch.as_tensor(lengths,device=device);D=torch.zeros((B,M,C),dtype=logp.dtype,device=device);D[:,0,0]=1;A=torch.zeros(B,dtype=logp.dtype,device=device)
    blank=torch.zeros((B,C),dtype=logp.dtype,device=device);blank[:,0]=1
    for t in range(T):
        r=torch.where((t<l)[:,None],p[:,t],blank);active=(t>=torch.clamp(l-last_frames,min=0))&(t<l)
        total=D.sum(2);base=torch.cat([(total*r[:,0,None])[:,:,None],D[:,:,1:]*r[:,None,1:]],2)
        delta=(total[:,:,None]-D[:,:,1:]).clamp_min(0)*r[:,None,1:]
        accept=hit&active[:,None,None];A=A+(delta*accept).sum((1,2))
        D=base.reshape(B,-1).scatter_add(1,dst,(delta*(~accept)).reshape(B,-1)).reshape(B,M,C)
    return A
