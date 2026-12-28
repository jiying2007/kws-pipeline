"""Counterfactual reset of only a PyTorch-compatible GRU at an explicit tick.
Input activations are already produced by the SAME causal convolution. Reset
does not reframe PCM, change convolution history, or imply a deployment policy."""
import numpy as np
from numpy_native_trainability import sigmoid

def recurrent_hidden(activations,params,reset_tick=None,initial=None):
    a=np.asarray(activations,dtype=float)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all():raise ValueError('bad pre-GRU features')
    H=params['gru.weight_hh_l0'].shape[1];T=len(a)
    if reset_tick is not None and(type(reset_tick)!=int or not 0<=reset_tick<T):raise ValueError('bad reset tick')
    h=np.zeros(H)if initial is None else np.asarray(initial,dtype=float).copy()
    if h.shape!=(H,)or not np.isfinite(h).all():raise ValueError('bad initial state')
    ip=a@params['gru.weight_ih_l0'].T+params['gru.bias_ih_l0'];out=[]
    for t,v in enumerate(ip):
        if t==reset_tick:h=np.zeros(H)
        q=h@params['gru.weight_hh_l0'].T+params['gru.bias_hh_l0']
        r=sigmoid(v[:H]+q[:H]);z=sigmoid(v[H:2*H]+q[H:2*H]);n=np.tanh(v[2*H:]+r*q[2*H:])
        h=(1-z)*n+z*h;out.append(h.copy())
    return np.asarray(out)
