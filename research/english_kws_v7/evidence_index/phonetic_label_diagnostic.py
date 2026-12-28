"""Label-inventory and alignment-null checks, diagnostic only.
No change to frozen historical acceptance paths or wake-word gates.
"""
import numpy as np
from weak_vowel_diagnostic import deletion_margin
from numpy_native_trainability import logsoftmax

def explicit_symbol_id(inventory,symbol):
    """Require exact IPA symbol, no stressed/unstressed substitution."""
    ids=[int(k) for k,v in inventory.items() if v==symbol]
    if len(ids)!=1 or ids[0]<=0:raise ValueError('missing or ambiguous nonblank symbol')
    return ids[0]

def replace_reference_position(paths,index,old,new):
    """Create separately labeled diagnostic paths from immutable inputs."""
    out=[]
    for path in paths:
        p=list(path)
        if not -len(p)<=index<len(p) or p[index]!=old or new<=0 or old==new:raise ValueError('reference mismatch')
        p[index]=new;out.append(p)
    return out

def alignment_nulls(logits,paths,index,seed=0):
    p=logsoftmax(np.asarray(logits,dtype=float));n,c=p.shape
    if c<2:raise ValueError('blank and phone labels required')
    b=float(np.exp(p[:,0]).mean());b=min(max(b,1e-12),1-1e-12)
    blank=np.full((n,c),np.log((1-b)/(c-1)));blank[:,0]=np.log(b)
    pool=np.log(np.maximum(np.exp(p).mean(0),1e-300));pool=np.tile(pool,(n,1))
    permutation=np.random.default_rng(seed).permutation(n)
    return {k:deletion_margin(x,paths,index)[0]for k,x in {'observed':p,'uniform':np.zeros_like(p),'blank_matched':blank,'token_marginal_matched':pool,'permuted':p[permutation]}.items()}

def explicit_vowel_paths(paths,rendered_vowels,inventory,legacy_id):
    """Map legacy ambiguous vowel positions only from explicit renderer symbols.
    Caller supplies ordered IPA vowel symbols; never infer acoustic realization.
    """
    ids=[explicit_symbol_id(inventory,v) for v in rendered_vowels]
    if not ids:raise ValueError('missing explicit vowels')
    result=[]
    for path in paths:
        a=list(path);p=[i for i,v in enumerate(a)if v==legacy_id]
        if len(p)!=len(ids):raise ValueError('ambiguous legacy vowel count')
        for i,v in zip(p,ids):a[i]=v
        result.append(a)
    return result
