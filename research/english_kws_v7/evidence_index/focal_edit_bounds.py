"""Reference-position identity bounds across all optimal unit edit alignments."""
import numpy as np

def focus_match(reference,prediction,position):
    r=list(reference);p=list(prediction);N,M=len(r),len(p)
    if type(position)!=int or not 0<=position<N:raise ValueError("invalid focus position")
    f=np.zeros((N+1,M+1),dtype=int);f[:,0]=np.arange(N+1);f[0]=np.arange(M+1)
    for i in range(1,N+1):
        for j in range(1,M+1):f[i,j]=min(f[i-1,j]+1,f[i,j-1]+1,f[i-1,j-1]+(r[i-1]!=p[j-1]))
    b=np.zeros_like(f);b[:,M]=np.arange(N,-1,-1);b[N]=np.arange(M,-1,-1)
    for i in range(N-1,-1,-1):
        for j in range(M-1,-1,-1):b[i,j]=min(b[i+1,j]+1,b[i,j+1]+1,b[i+1,j+1]+(r[i]!=p[j]))
    total=f[N,M];valid=[];i=position
    for j in range(M+1):
        if f[i,j]+1+b[i+1,j]==total:valid.append(False)
        if j<M and f[i,j]+(r[i]!=p[j])+b[i+1,j+1]==total:valid.append(r[i]==p[j])
    if not valid:raise ArithmeticError("no optimum consumes focus position")
    return dict(distance=int(total),possible=bool(any(valid)),forced=bool(all(valid)))
