"""Auditable synthetic boundary controls; low-energy run is not a word alignment."""
import numpy as np
def interior_low_energy(pcm,frame_samples=320,relative_db=-35.,absolute_rms=8.):
    a=np.asarray(pcm)
    if a.ndim!=1 or not len(a)or a.dtype!=np.int16 or type(frame_samples)is not int or frame_samples<=0 or not np.isfinite(relative_db)or relative_db>=0 or not np.isfinite(absolute_rms)or absolute_rms<0:raise ValueError('invalid PCM/parameters')
    n=len(a)//frame_samples
    if not n:return dict(active_frames=0,gap_samples=0,gap=None)
    x=a[:n*frame_samples].reshape(n,frame_samples).astype(np.float64);r=np.sqrt(np.mean(x*x,axis=1));peak=float(r.max());cut=max(absolute_rms,peak*10**(relative_db/20));active=np.flatnonzero(r>cut)
    if len(active)<2:return dict(active_frames=len(active),gap_samples=0,gap=None)
    gaps=np.diff(active)-1;k=int(np.argmax(gaps));size=int(gaps[k])*frame_samples
    return dict(active_frames=len(active),gap_samples=size,gap=[int(active[k]+1)*frame_samples,int(active[k+1])*frame_samples]if size else None)
def exact_splice(prefix,body,zeros=1280,lead=3200,tail=8000):
    a=np.asarray(prefix);b=np.asarray(body)
    if a.ndim!=1 or b.ndim!=1 or not len(a)or not len(b)or a.dtype!=np.int16 or b.dtype!=np.int16 or any(type(x)is not int or x<0 for x in (zeros,lead,tail)):raise ValueError('invalid paste contract')
    return np.r_[np.zeros(lead,np.int16),a,np.zeros(zeros,np.int16),b,np.zeros(tail,np.int16)]
