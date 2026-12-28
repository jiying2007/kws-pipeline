"""Explicit IPA Matcha + Vocos official graphs; no native G2P truth claim."""
import numpy as np

def token_sequence(phones,inventory,pad=0):
    if not phones or '^' not in inventory or '$' not in inventory or '_' not in inventory or inventory['_']!=pad:raise ValueError('bad inventory')
    # One code point per eSpeak token, with BOS, EOS and interleaved pad.
    ids=[inventory['^'],*[inventory[x]for x in phones],inventory['$']]
    z=np.full(2*len(ids)+1,pad,np.int64);z[1::2]=ids
    return z

def inverse_vocos(mag,cos,sin,n_fft=1024,hop=256):
    *_,T=mag.shape
    if mag.ndim!=2 or mag.shape[0]!=n_fft//2+1 or T<2 or cos.shape!=mag.shape or sin.shape!=mag.shape or not all(np.isfinite(s).all()for s in (mag,cos,sin)) or np.any(mag<0):raise ValueError('invalid Vocos spectrum')
    spec=mag.astype(float)*(cos+1j*sin);frames=np.fft.irfft(spec,n=n_fft,axis=0)
    w=np.hanning(n_fft+1)[:-1];out=np.zeros((T-1)*hop+n_fft);norm=np.zeros_like(out)
    for i in range(T):
        a=i*hop;out[a:a+n_fft]+=frames[:,i]*w;norm[a:a+n_fft]+=w*w
    a=n_fft//2;b=len(out)-a
    if np.any(norm[a:b]<=1e-12):raise ValueError('zero overlap')
    return out[a:b]/norm[a:b]
