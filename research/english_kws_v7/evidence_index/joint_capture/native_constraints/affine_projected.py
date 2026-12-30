"""Exact small-active-set Euclidean halfspace projection (<=3 constraints).
None indicates no numerically verified feasible candidate. Caller checks real nonlinear constraints."""
import itertools,torch
def project_affine(d,rows,rhs,tol=1e-9):
    if len(rows)!=len(rhs) or len(rows)>3:raise ValueError('constraint count')
    dtype=d.dtype;d=d.double();aa=[];bb=[]
    for row,b in zip(rows,rhs):
        row=row.double();n=float(row.norm())
        if n<=1e-12:
            if float(b)<-tol:return None
            continue
        aa.append(row/n);bb.append(float(b)/n)
    if not aa:return d.to(dtype)
    A=torch.stack(aa);b=torch.tensor(bb,dtype=torch.float64,device=d.device)
    feasible=lambda z:bool(torch.all(A@z<=b+tol))
    candidates=[d]if feasible(d)else []
    for k in range(1,len(aa)+1):
        for idx in itertools.combinations(range(len(aa)),k):
            X=A[list(idx)];y=b[list(idx)];G=X@X.T;v=X@d-y
            if float(torch.linalg.svdvals(G)[-1])<1e-12:continue
            l=torch.linalg.solve(G,v);z=d-X.T@l
            if bool(torch.all(l>=-tol))and feasible(z):candidates.append(z)
    if not candidates:return None
    return min(candidates,key=lambda z:float((z-d).square().sum())).to(dtype)
