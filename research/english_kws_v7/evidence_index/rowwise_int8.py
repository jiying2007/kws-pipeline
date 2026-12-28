"""Per-time-row symmetric activation quantization with UINT8 storage.
A complete row has no dependence on future rows. Does not make a globally
contextual encoder causal; all upstream support must independently be verified.
"""
import numpy as np

def quantize_rows(x):
    a=np.asarray(x,dtype=np.float32)
    if a.ndim<2 or not a.size or not np.isfinite(a).all():raise ValueError('invalid activations')
    scale=np.maximum(np.max(np.abs(a),axis=-1,keepdims=True),np.float32(1e-8))/np.float32(127)
    q=np.clip(np.rint(a/scale)+np.float32(128),0,255).astype(np.uint8)
    return q,scale

def matmul_rows(x,w,weight_scale):
    a,s=quantize_rows(x);W=np.asarray(w)
    if W.dtype!=np.int8 or W.ndim!=2 or a.shape[-1]!=W.shape[0]or not np.isfinite(weight_scale)or weight_scale<=0:raise ValueError('invalid weights')
    return ((a.astype(np.int32)-128)@W.astype(np.int32)).astype(np.float32)*s*np.float32(weight_scale)

def complete_conv_ticks(samples,right_support=2520,hop=320):
    if any(type(x)is not int for x in (samples,right_support,hop))or samples<0 or right_support<=0 or hop<=0:raise ValueError('invalid clock')
    return max(0,(samples-right_support)//hop+1)
