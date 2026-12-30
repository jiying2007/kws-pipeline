"""Research-only WavLM matched-clock context and GroupNorm attribution.
The normalization-tail arm inherits only first-conv long-window normalization,
not older downstream tokens; native branches remain unmodified.
"""
import numpy as np
import torch
from causal_blocks import windows
def paired_windows(pcm,short=16,long=48):
    if long<=short:raise ValueError('long context must exceed short')
    a,c,t=windows(pcm,context=short);b,cc,tt=windows(pcm,context=long)
    if not np.array_equal(c,cc)or not np.array_equal(t,tt)or not np.array_equal(a,b[:,-a.shape[1]:]):raise ValueError('physical support mismatch')
    return a,b,c,t
@torch.inference_mode()
def encode_native_and_norm_tail(model,long_pcm,short_pcm):
    """Two real forwards at the same physical release. No extra future audio.
    Crop the *first convolution output* at its stride-5 grid (before downstream conv).
    """
    x=np.asarray(short_pcm);y=np.asarray(long_pcm)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y)or x.shape[1]!=5200 or y.shape[1]!=15440 or not np.array_equal(x,y[:,-5200:]):raise ValueError('not paired')
    first=model.feature_extractor.conv_layers[0]
    if not isinstance(first.layer_norm,torch.nn.GroupNorm)or first.conv.stride!=(5,)or first.conv.kernel_size!=(10,):raise ValueError('unsupported feature encoder')
    a=torch.tensor(x,dtype=torch.float32)/32768.;b=torch.tensor(y,dtype=torch.float32)/32768.
    saved={}
    def capture(_m,_args,out):
        saved['tail']=out[:,:,-1039:].clone()
    h=first.register_forward_hook(capture)
    try:z=model(b,output_hidden_states=True,return_dict=True)
    finally:h.remove()
    if z.last_hidden_state.shape[1]!=48 or saved['tail'].shape[-1]!=1039:raise ValueError('wrong long support')
    def replace(_m,_args,out):
        if out.shape!=saved['tail'].shape:raise ValueError('wrong first-conv shape')
        return saved['tail']
    h=first.register_forward_hook(replace)
    try:q=model(a,output_hidden_states=True,return_dict=True)
    finally:h.remove()
    if q.last_hidden_state.shape[1]!=16:raise ValueError('wrong short support')
    return {k:v.hidden_states[12][:,-4:].numpy().copy().reshape(-1,768)for k,v in [('native48',z),('normtail',q)]}
@torch.inference_mode()
def diagnose_first_conv(model,long_pcm,short_pcm):
    """Exact shared-grid before and after GroupNorm, and no-op replacement parity."""
    x=torch.tensor(short_pcm,dtype=torch.float32)/32768.;y=torch.tensor(long_pcm,dtype=torch.float32)/32768.
    first=model.feature_extractor.conv_layers[0]
    s=first.conv(x[:,None]);l=first.conv(y[:,None]);tail=l[:,:,-s.shape[-1]:]
    raw=float((s-tail).abs().max());post=float((first.layer_norm(s)-first.layer_norm(l)[:,:,-s.shape[-1]:]).square().mean())
    z=model(x,return_dict=True).last_hidden_state
    captured={}
    def cap(_m,_i,o):captured['out']=o.clone()
    h=first.register_forward_hook(cap)
    try:q=model(x,return_dict=True).last_hidden_state
    finally:h.remove()
    h=first.register_forward_hook(lambda _m,_i,_o:captured['out'])
    try:r=model(x,return_dict=True).last_hidden_state
    finally:h.remove()
    return dict(pre_groupnorm_max=raw,post_groupnorm_mse=post,noop_max=float((z-r).abs().max()),capture_max=float((z-q).abs().max()))
