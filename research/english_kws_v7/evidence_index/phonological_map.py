"""Explicit broad English ARPAbet prototype features, not measured articulation.
Blank and OTHER are excluded from conditional attribute targets, but their
probabilities are preserved by the phone objective.
"""
import numpy as np
NAMES=('vowel','voiced','sonorant','stop','fricative','affricate','nasal','approximant','labial','coronal','dorsal','lateral','rhotic','strident','high','low','back','rounded')
_GROUPS={
'vowel':'AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW',
'voiced':'AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW B D G DH JH L M N NG R V W Y Z ZH',
'sonorant':'AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW L M N NG R W Y',
'stop':'P B T D K G','fricative':'F V TH DH S Z SH ZH HH','affricate':'CH JH','nasal':'M N NG',
'approximant':'L R W Y','labial':'P B F V M W','coronal':'T D TH DH S Z SH ZH CH JH N L R','dorsal':'K G NG W Y',
'lateral':'L','rhotic':'R ER','strident':'S Z SH ZH CH JH',
'high':'IY IH UW UH Y W','low':'AA AE AW AY','back':'AA AO UH UW OW W','rounded':'AO OW UH UW W OY'}
def prototypes(phone_ids):
    if len(phone_ids)!=39 or set(phone_ids.values())!=set(range(1,40)):raise ValueError('exact ARPA 39 mapping required')
    out=np.zeros((39,len(NAMES)),np.float32)
    for j,name in enumerate(NAMES):
        for ph in _GROUPS[name].split():out[phone_ids[ph]-1,j]=1
    return out
def conditional_attributes(p,table):
    """Known phone posterior mass and attributes conditional upon known phone.
    p is 43-way normalized nonnegative probability. Unsupported mass yields no target.
    """
    x=np.asarray(p);a=np.asarray(table)
    if x.ndim<1 or x.shape[-1]!=43 or a.shape!=(39,len(NAMES)) or not np.isfinite(x).all() or not np.isfinite(a).all() or np.any((x<0)|(x>1))or np.max(abs(x.sum(-1)-1))>1e-5:raise ValueError('invalid distribution or prototypes')
    known=x[...,1:40].sum(-1);v=x[...,1:40]@a
    return known,np.divide(v,known[...,None],out=np.zeros_like(v),where=known[...,None]>0)
