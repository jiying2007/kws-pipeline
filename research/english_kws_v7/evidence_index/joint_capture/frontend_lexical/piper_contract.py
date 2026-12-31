"""Native Piper interleaved phoneme IDs contract.
Do not silently discard symbols; reject unrecognized input and malformed special tokens.
This is a generic helper, not an acoustic qualification certificate.
"""
def phoneme_ids(symbols, mapping, *, bos_pad=True):
    if not isinstance(bos_pad, bool):raise ValueError('bos_pad flag')
    for s in ('^','_','$'):
        if s not in mapping or len(mapping[s])!=1:raise ValueError("missing or malformed special")
    if len({mapping[s][0]for s in ('^','_','$')})!=3:raise ValueError('special IDs overlap')
    result=list(mapping['^'])+(list(mapping['_'])if bos_pad else [])
    for s in symbols:
        if s in ('^','_','$') or s not in mapping or not mapping[s]:raise ValueError(f"unmapped/reserved symbol: {s}")
        result.extend(mapping[s]);result.extend(mapping['_'])
    result.extend(mapping['$'])
    return result
