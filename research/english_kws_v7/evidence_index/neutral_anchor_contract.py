"""Consensus of distinct observer families' neutral neighbor bounds.

No estimated phone or role label is treated as truth. An unsupported or
discordant bound never becomes an automatic negative prediction.
"""
from statistics import median

def consensus_neighbor_bounds(rows,tolerance=960):
    if type(tolerance)is not int or tolerance<0:raise ValueError('tolerance')
    bounds={}
    for family,b in rows:
        if not isinstance(family,str)or not family:raise ValueError('family')
        if b is None:continue
        if not isinstance(b,(tuple,list))or len(b)!=3 or any(type(x)is not int for x in b):
            raise ValueError('integer bounds')
        if not 0<=b[0]<=b[1]<b[2]:return None
        t=tuple(b)
        if family in bounds and bounds[family]!=t:return None
        bounds[family]=t
    if len(bounds)<2:return None
    cols=list(zip(*bounds.values()))
    if any(max(c)-min(c)>tolerance for c in cols):return None
    z=tuple(round(median(c))for c in cols)
    return z if z[0]<=z[1]<z[2] else None
