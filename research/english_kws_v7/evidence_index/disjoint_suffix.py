"""Set-correct body-only comparator for same-window recent CTC acceptance.
Full query ends in the body query; acceptance of full implies acceptance of body
at the same completion instant. Subtract the full event before comparing.
"""
import math
def exclusive_suffix(full,body,full_query,body_query):
    if not full_query or not body_query or tuple(full_query[-len(body_query):])!=tuple(body_query):
        raise ValueError("body must be exact suffix")
    if not all(math.isfinite(x) and 0<=x<=1 for x in (full,body)):
        raise ValueError("invalid masses")
    if full>body and full-body>1e-12*max(full,body,1e-300):
        raise ValueError("subset violation")
    return max(0.,body-full)
