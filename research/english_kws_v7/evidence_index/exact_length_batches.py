"""Group equal-length feature matrices without introducing padding.

Grouping does not guarantee model invariance. Validate distinct inputs against
singleton hidden states and retain per-row posterior readback before adoption.
"""
from collections import defaultdict
from math import isfinite

def exact_length_batches(lengths, max_batch):
    if not isinstance(max_batch,int) or isinstance(max_batch,bool) or max_batch<1:
        raise ValueError("positive integer max batch required")
    buckets=defaultdict(list)
    for i,n in enumerate(lengths):
        if not isinstance(n,int) or isinstance(n,bool) or n<1:
            raise ValueError("positive integer feature length required")
        buckets[n].append(i)
    return [ids[j:j+max_batch] for n,ids in sorted(buckets.items()) for j in range(0,len(ids),max_batch)]

def hidden_parity_pass(rows, layer_keys, tolerance=1e-4):
    if not isfinite(tolerance) or tolerance<0:raise ValueError("invalid tolerance")
    rows=list(rows);keys=set(layer_keys)
    if not rows or not keys or 'logp' not in keys:return False
    for row in rows:
        errors=row.get('errors',{})
        if row.get('greedy_equal') is not True or set(errors)!=keys:return False
        for v in errors.values():
            if not isinstance(v,(int,float)) or isinstance(v,bool) or not isfinite(v) or not 0<=v<=tolerance:return False
    return True
