"""Numpy inference of generic 13-feature logistic or tanh proposal head.
Weights trained elsewhere; no Torch dependency at inference, no hidden state.
"""
import numpy as np
def proposal_odds(features,mean,std,weights):
    x=np.asarray(features,np.float32);mu=np.asarray(mean,np.float32);sd=np.asarray(std,np.float32)
    if x.ndim<1 or x.shape[-1]!=13 or mu.shape!=(13,)or sd.shape!=(13,)or not np.isfinite(x).all()or not np.isfinite(mu).all()or not np.isfinite(sd).all()or np.any(sd<=0):raise ValueError('bad proposal normalization')
    a=((x-mu)/sd).clip(-20,20)
    w={k:np.asarray(v,np.float32)for k,v in weights.items()}
    if any(not np.isfinite(v).all()for v in w.values()):raise ValueError('nonfinite weights')
    if set(w)=={'net.weight','net.bias'}:
        if w['net.weight'].shape!=(1,13)or w['net.bias'].shape!=(1,):raise ValueError('bad logistic weights')
        y=a@w['net.weight'].T+w['net.bias']
    elif set(w)=={'net.0.weight','net.0.bias','net.2.weight','net.2.bias'}:
        n=w['net.0.weight'].shape[0]
        if w['net.0.weight'].shape!=(n,13)or w['net.0.bias'].shape!=(n,)or w['net.2.weight'].shape!=(1,n)or w['net.2.bias'].shape!=(1,)or n<1:raise ValueError('bad MLP weights')
        y=np.tanh(a@w['net.0.weight'].T+w['net.0.bias'])@w['net.2.weight'].T+w['net.2.bias']
    else:raise ValueError('unknown head weights')
    return np.exp(y[...,0].clip(-18,18))
