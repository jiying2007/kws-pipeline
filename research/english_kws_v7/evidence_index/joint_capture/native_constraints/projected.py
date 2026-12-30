"""Two-constraint Euclidean direction projection, generic and tested."""
import torch
def project_two(d,a,b,tol=1e-10):
    # Normalize nonzero gradients; discard exact zero constraints.
    rows=[x/x.norm() for x in (a,b) if float(x.norm())>tol]
    if not rows:return d.clone()
    d=d.double();rows=[x.double()for x in rows]
    feasible=lambda v:all(float(torch.dot(x,v))<=tol for x in rows)
    options=[torch.zeros_like(d)]
    if feasible(d):options.append(d)
    for x in rows:
        z=d-torch.dot(x,d)*x/torch.dot(x,x)
        if feasible(z):options.append(z)
    if len(rows)==2:
        M=torch.stack(rows);G=M@M.T;v=M@d
        if abs(float(torch.linalg.det(G)))>1e-12:
            l=torch.linalg.solve(G,v);z=d-M.T@l
            if bool((l>=-tol).all())and feasible(z):options.append(z)
    return min(options,key=lambda v:float((v-d).square().sum())).to(a.dtype)
