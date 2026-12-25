"""Fixed posterior features for controlled frozen-encoder readout experiments."""
import numpy as np

def normalized_posterior(logp):
    a=np.asarray(logp,dtype=np.float64)
    if a.ndim!=2 or min(a.shape)<1 or not np.isfinite(a).all():raise ValueError("invalid posterior log probabilities")
    mx=a.max(axis=1,keepdims=True); exp=np.exp(a-mx); scale=exp.sum(axis=1,keepdims=True); lse=mx+np.log(scale)
    if np.max(np.abs(lse))>1e-4:raise ValueError("not normalized log probabilities")
    return (exp/scale).astype(np.float32)

def shifted_control(p):
    a=np.asarray(p)
    if a.ndim!=2 or min(a.shape)<1 or not np.isfinite(a).all() or np.any(a<0) or not np.allclose(a.sum(1),1,rtol=0,atol=1e-5):raise ValueError("invalid probabilities")
    return np.roll(a,len(a)//2,axis=0)

def fit_train_scaler(xs,floor=.02):
    vals=list(xs)
    if not vals or not np.isfinite(floor) or floor<=0 or any(np.asarray(x).ndim!=2 or min(np.asarray(x).shape)<1 or not np.isfinite(x).all() for x in vals):raise ValueError("invalid training feature matrices")
    x=np.concatenate(vals,axis=0)
    return x.mean(0,dtype=np.float64).astype(np.float32),np.maximum(x.std(0,dtype=np.float64),floor).astype(np.float32)
