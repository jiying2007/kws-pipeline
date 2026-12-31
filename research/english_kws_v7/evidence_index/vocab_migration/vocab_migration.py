"""Explicit 39-phone ARPAbet expansion; no silent blank/OOV mapping."""
import numpy as np
from scipy.special import logsumexp
VOWELS=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
PHONES=tuple('AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split())
def expand(old):
    if len(old)!=len(set(old)) or not len(old) or old[0] != '<blank>' or not set(old[1:])<=set(PHONES):raise ValueError('invalid old map')
    new=tuple(old)+tuple(x for x in PHONES if x not in old)
    if len(new)!=40 or new[1:][:len(old)-1]!=tuple(old[1:]):raise ValueError('expansion')
    return new
def normalized_phone(p):
    if not isinstance(p,str) or not p:raise ValueError('invalid phone')
    if p[-1] in '012':
        if p[:-1] not in VOWELS:raise ValueError('invalid stress '+p)
        p=p[:-1]
    if p not in PHONES:raise ValueError('unknown phone '+p)
    return p
def encode(tokens,vocab):
    ids={s:i for i,s in enumerate(vocab)}
    out=[]
    for p in tokens:
        q=normalized_phone(p)
        if q not in ids or ids[q]==0:raise ValueError('unknown/blank target '+p)
        out.append(ids[q])
    return out
def inject_mass(old,added,alpha):
    if added<=0 or not 0<alpha<1:raise ValueError('bad mass')
    p=np.asarray(old,dtype=np.float64);p=p-logsumexp(p,axis=-1,keepdims=True)
    new=np.full((len(p),added),np.log(alpha/added))
    return np.concatenate([p+np.log1p(-alpha),new],axis=-1)
def conditional_old(full,old_n):
    p=np.array(full,dtype=np.float64,copy=True);p-=logsumexp(p,axis=-1,keepdims=True)
    x=p[:,:old_n];old_mass=logsumexp(x,axis=-1,keepdims=True)
    return x-old_mass,old_mass[:,0]
