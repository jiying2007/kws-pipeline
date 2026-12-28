"""Exact prefix eligibility for sparse refresh. No target labels or model access."""
import numpy as np

def refresh_plan(n_samples,n_ticks,refresh=2,hop=640,local_end=880):
    """Fixed refresh ticks; causal hold has no extra right-context wait.
    Last FBank partial frame uses known utterance endpoint, not live padding.
    A delayed readout from the next refresh is a *separate* diagnostic.
    """
    if min(n_samples,n_ticks,refresh,hop,local_end)<=0:raise ValueError('invalid clock')
    return [(t,min(n_samples,t*hop+local_end))for t in range(0,n_ticks,refresh)]

def stitch_available(ticks,values,masks,n_ticks,refresh=2):
    """For each requested tick, copy only most recently available refresh.
    values[k] and masks[k] are single already aligned refresh rows.
    """
    if list(ticks)!=list(range(0,n_ticks,refresh)) or n_ticks<=0:raise ValueError('unexpected refresh roster')
    v=np.asarray(values);m=np.asarray(masks)
    if v.ndim!=2 or len(v)!=len(ticks) or m.shape!=(len(ticks),) or m.dtype!=bool or not np.isfinite(v).all():raise ValueError('invalid refresh values')
    i=np.arange(n_ticks)//refresh
    return v[i],m[i]

def center_on_valid(v,mask):
    a=np.asarray(v,dtype=float);k=np.asarray(mask,dtype=bool)
    if a.ndim!=2 or k.shape!=(len(a),) or not k.any() or not np.isfinite(a).all():raise ValueError('invalid frame support')
    y=a-a[k].mean(0);y[~k]=0
    return y

def offline_past_center_control(v,mask,refresh=2):
    """Offline tensor with only past-index centering and sparse sample-hold.
    This controls the centering operation, NOT future dependence of v itself.
    """
    a=np.asarray(v,dtype=float);k=np.asarray(mask,dtype=bool)
    if a.ndim!=2 or k.shape!=(len(a),) or not len(a) or not k.any() or refresh<1 or not np.isfinite(a).all():raise ValueError('invalid control')
    ticks=list(range(0,len(a),refresh));vals=[];valid=[]
    for t in ticks:
        z=k[:t+1]
        if k[t] and z.any():vals.append(a[t]-a[:t+1][z].mean(0));valid.append(True)
        else:vals.append(np.zeros(a.shape[1]));valid.append(False)
    return stitch_available(ticks,vals,np.array(valid,bool),len(a),refresh)
