import numpy as np

def filler_summary(f):
    f=np.asarray(f,float)
    if f.ndim!=3 or not f.shape[-1] or np.isnan(f).any() or np.isposinf(f).any():raise ValueError("invalid filler lattice")
    mx=np.max(f,axis=-1)
    # Mean over configured bank, including impossible alternatives as zero mass.
    mean=np.logaddexp.reduce(f,axis=-1)-np.log(f.shape[-1])
    return mx,mean

def competition(z,f,mode):
    z=np.asarray(z,float);f=np.asarray(f,float)
    if z.ndim!=3 or z.shape[-1]!=2 or f.shape[:2]!=z.shape[:2] or np.isnan(z).any() or np.isposinf(z).any():raise ValueError("bad roles")
    mx,mean=filler_summary(f)
    if mode=="rank_blank":return z.copy()
    if mode=="posterior":return z-np.logaddexp(0,z[:,:,::-1])
    if mode=="max":return z-np.maximum(0,mx)[:,:,None]
    if mode=="mean_joint":return z-np.logaddexp(np.logaddexp(0,z[:,:,::-1]),mean[:,:,None])
    raise ValueError("unknown competition")

def calibration_features(z,f,mode):
    mx,mean=filler_summary(f);z=np.asarray(z,float)
    parts=[z,z[:,:,::-1]]
    if mode=="role_filler":
        parts+= [np.broadcast_to(mx[:,:,None],z.shape),np.broadcast_to(mean[:,:,None],z.shape)]
    elif mode!="role":raise ValueError("invalid calibration mode")
    # Missing competitor is explicitly capped for calibration only, not for ranking.
    parts=[np.where(np.isfinite(x),np.clip(x,-12,12),-12) for x in parts]
    parts.append(np.ones_like(z))
    return np.stack(parts,axis=-1)
