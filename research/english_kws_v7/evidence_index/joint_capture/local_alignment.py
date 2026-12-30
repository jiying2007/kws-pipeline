"""Conservative token anchors: must be the unique exact match in every optimal edit path."""
import numpy as np
def unique_exact(expected,observed):
    n,m=len(expected),len(observed);f=np.zeros((n+1,m+1),np.int32);f[:,0]=np.arange(n+1);f[0]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            f[i,j]=min(f[i-1,j]+1,f[i,j-1]+1,f[i-1,j-1]+(expected[i-1]!=observed[j-1]))
    b=np.zeros_like(f);b[:,m]=np.arange(n,-1,-1);b[n]=np.arange(m,-1,-1)
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            b[i,j]=min(b[i+1,j]+1,b[i,j+1]+1,b[i+1,j+1]+(expected[i]!=observed[j]))
    total=f[n,m];out={}
    for i in range(n):
        # All possible optimal edges that consume expected token i.
        exact=[];bad=False
        for j in range(m+1):
            if f[i,j]+1+b[i+1,j]==total:bad=True
            if j<m and f[i,j]+(expected[i]!=observed[j])+b[i+1,j+1]==total:
                if expected[i]==observed[j]:exact.append(j)
                else:bad=True
        if len(exact)==1 and not bad:out[i]=exact[0]
    return out,int(total)
