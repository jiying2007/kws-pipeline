"""Token intervention and style-row validation for local phonetic renderers.

This checks inputs, never pronunciation or source independence.
"""
import hashlib
import numpy as np

def prepare_tokens(phones, vocab, styles, bos=0, eos=0):
    if not isinstance(phones, str) or not phones:
        raise ValueError("empty phoneme sequence")
    if any(c not in vocab for c in phones):
        raise ValueError("unsupported phoneme token")
    ids=[vocab[c] for c in phones]
    if any(not isinstance(i,int) or isinstance(i,bool) or i<=0 for i in ids):
        raise ValueError("invalid phoneme id")
    style=np.asarray(styles)
    row=len(ids)-1
    if style.ndim!=2 or row>=len(style) or style.shape[1]!=256 or style.dtype!=np.float32:
        raise ValueError("style table mismatch")
    selected=style[row:row+1].copy()
    if not np.isfinite(selected).all():
        raise ValueError("nonfinite style")
    seq=np.array([[bos,*ids,eos]],dtype=np.int64)
    return seq,selected,row

def exact_token_intervention(left,right):
    """Require the same style row and realized vector; one interior token changes."""
    a,s,i=left;b,t,j=right
    if a.shape!=b.shape or i!=j or not np.array_equal(s,t):
        return False
    if a.ndim!=2 or a.shape[0]!=1 or a.shape[1]<3:
        return False
    changed=np.flatnonzero(a[0]!=b[0])
    return len(changed)==1 and 0<changed[0]<a.shape[1]-1

def receipt(seq,style,row):
    return {"input_sha256":hashlib.sha256(np.ascontiguousarray(seq).tobytes()).hexdigest(),
            "style_sha256":hashlib.sha256(np.ascontiguousarray(style).tobytes()).hexdigest(),
            "style_row":int(row)}
