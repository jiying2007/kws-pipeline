"""Nominal convolution geometry, explicit tap semantics, and cache gate.
Nominal receptive field is not actual causal support when GroupNorm/attention use time.
"""
def conv_geometry(kernels, strides):
    if len(kernels)!=len(strides) or not kernels or any(type(k) is not int or k<=0 for k in (*kernels,*strides)):
        raise ValueError('geometry')
    support=1;stride=1
    for k,s in zip(kernels,strides):
        support+=(k-1)*stride;stride*=s
    return support,stride
def row_count(samples,support=400,stride=320):
    if samples<0 or support<=0 or stride<=0:raise ValueError('geometry')
    return max(0,(samples-support)//stride+1)
def nominal_row_span(index,support=400,stride=320):
    if index<0:raise ValueError('index')
    return index*stride,index*stride+support
def cache_permitted(probe,atol=1e-5):
    # A finite repeat alone is insufficient: suffix and padded changes must pass too.
    import math
    return all(k in probe and math.isfinite(probe[k]) and 0<=probe[k]<=atol for k in ('repeat','padded','mixed','longer_prefix'))
