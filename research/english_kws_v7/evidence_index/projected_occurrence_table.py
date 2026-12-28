"""Raw-symbol transition table for exact collapse-then-project occurrence."""
import numpy as np
def projected_destination(query,mapping):
    q=tuple(query);m=tuple(map(tuple,mapping));L=len(q);C=len(m)
    if not 1<=L<65535 or C<2 or m[0] or any(int(v)!=v or v<=0 for v in q)or any(int(v)!=v or v<=0 for a in m for v in a):raise ValueError("invalid query/mapping")
    out=np.empty((L,C-1),np.uint16)
    for i in range(L):
        for k in range(1,C):
            a=q[:i]+m[k]
            if any(a[j:j+L]==q for j in range(len(a)-L+1)):out[i,k-1]=L
            else:out[i,k-1]=max(j for j in range(min(L-1,len(a))+1)if j==0 or a[-j:]==q[:j])
    return out
