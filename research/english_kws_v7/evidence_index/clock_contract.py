"""ZIPA CTC graph row-length and reflected frontend support; not phone boundaries."""
def expected_length(n):
    if type(n) is not int or n<9:raise ValueError('fbank length')
    return (n-7)//2
def validated_length(n,length,width):
    expected=expected_length(n)
    if type(length) is not int or type(width) is not int or length!=expected or not 0<length<=width:
        raise ValueError('CTC output length contract')
    return length
def raw_support(i):
    if type(i) is not int or i<0:raise ValueError('row')
    return 160*i-120,160*i+280
def right_reflection(i,visible):
    if type(visible) is not int or visible<400:raise ValueError('visible count')
    return max(0,raw_support(i)[1]-visible)
def stable_hits(hits,available):
    if len(hits)!=len(available) or not available or any(type(x) is not bool for x in hits+available):raise ValueError('measurements')
    if not all(available):return None
    # Require at least two measured hits, all remaining sampled decisions hit.
    for i in range(len(hits)-1):
        if all(hits[i:]):return i
    return None
def checked_singleton_shape(n,shape,lengths,vocab=127):
    """Reject batch/padded output for score parity, even if per-item length fits."""
    if len(shape)!=3 or shape[0]!=1 or shape[2]!=vocab or len(lengths)!=1:raise ValueError('singleton output')
    length=validated_length(n,lengths[0],shape[1])
    if shape[1]!=length:raise ValueError('padded output not admitted')
    return length
