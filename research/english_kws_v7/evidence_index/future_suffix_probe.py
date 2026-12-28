"""Matched suffix interventions: preserve original prefix, length, and dtype.
Diagnostic only: synthetic splices establish context sensitivity, not phone truth.
"""
import hashlib
import numpy as np

def variants(pcm, cut, donor=None, donor_cut=None):
    x=np.asarray(pcm)
    if x.ndim!=1 or x.dtype!=np.int16 or not 0<cut<len(x):
        raise ValueError('invalid PCM16/cut')
    reverse=x.copy();reverse[cut:]=x[cut:][::-1]
    mute=x.copy();mute[cut:]=0
    result={'original':x.copy(),'repeat':x.copy(),'reverse':reverse,'mute':mute}
    if donor is not None:
        d=np.asarray(donor)
        if d.ndim!=1 or d.dtype!=np.int16 or donor_cut is None or not 0<donor_cut<len(d):
            raise ValueError('invalid donor')
        swap=x.copy();swap[cut:]=0
        n=min(len(d)-donor_cut,len(x)-cut)
        swap[cut:cut+n]=d[donor_cut:donor_cut+n]
        result['matched_context']=swap
    if any(y.shape!=x.shape or y.dtype!=x.dtype or not np.array_equal(y[:cut],x[:cut]) for y in result.values()):
        raise RuntimeError('prefix invariant')
    return result

def pcm_digest(x):
    return hashlib.sha256(np.asarray(x,dtype='<i2').tobytes()).hexdigest()

def frame_probe(p, ticks, phone_ids):
    """Posterior on frozen ticks/phone identities, no realignment after treatment."""
    p=np.asarray(p,float);ticks=np.asarray(ticks,int);ids=np.asarray(phone_ids,int)
    if p.ndim!=2 or not np.isfinite(p).all() or len(ticks)==0 or len(ids)==0 or np.any(ticks<0) or np.any(ticks>=len(p)) or np.any(ids<1) or np.any(ids>=p.shape[1]):
        raise ValueError('invalid probe')
    z=p[ticks];m=np.exp(z[:,np.unique(ids)]).sum(1)
    return float(m.mean()), z.copy()
