"""Weight and calibration-output subspace factorization of linear operators."""
import numpy as np
def factor(weight,rank,mean=None,cov=None):
    w=np.asarray(weight,dtype=np.float64)
    if w.ndim!=2 or not np.isfinite(w).all() or not 0<rank<=min(w.shape):raise ValueError("rank or weight")
    if cov is None:
        if mean is not None:raise ValueError("mean without covariance")
        _,_,v=np.linalg.svd(w,full_matrices=False);u=v[:rank].T;m=np.zeros(w.shape[1])
    else:
        m=np.asarray(mean,dtype=np.float64);c=np.asarray(cov,dtype=np.float64)
        if m.shape!=(w.shape[1],)or c.shape!=(w.shape[1],w.shape[1])or not np.isfinite(m).all()or not np.isfinite(c).all()or not np.allclose(c,c.T):raise ValueError("statistics")
        _,v=np.linalg.eigh(c);u=v[:,-rank:]
    # xW -> (xWU)U^T + E[xW](I-UU^T)
    return (w@u).astype(np.float32),u.T.astype(np.float32),(m-(m@u)@u.T).astype(np.float32)
def mac_count(input_dim,output_dim,rank,positions):
    if min(input_dim,output_dim,rank,positions)<=0 or rank>min(input_dim,output_dim):raise ValueError("dimensions")
    return rank*(input_dim+output_dim)*positions
