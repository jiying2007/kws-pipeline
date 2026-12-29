"""Compose literal complete components with an explicit finite boundary set.
No arbitrary wildcard, phone removal, or target-dependent tuning.
"""
def compose_variants(first,second,boundaries=((),)):
    a={tuple(x)for x in first};b={tuple(x)for x in second};g={tuple(x)for x in boundaries}
    if not a or not b or not g or any(not p for p in a|b):raise ValueError("missing complete component")
    if any(any(not isinstance(k,int)or k<=0 for k in x)for x in a|b|g):raise ValueError("invalid token")
    return sorted({x+y+z for x in a for y in g for z in b})

def conditional_component(full,part):
    if not 0<=full<=1 or not 0<=part<=1 or full>part+1e-10:raise ValueError("event subset")
    if part==0:return None
    return min(1.,full/part)
