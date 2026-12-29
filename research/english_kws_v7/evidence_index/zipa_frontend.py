"""Kaldi-style ZIPA 16 kHz normalized-float, 80-bin log power mel.
Matches declared 25/10 ms reflected (snip_edges=False), 20–7600 Hz,
zero dither, DC removal, Povey and preemphasis. Independent NumPy path.
"""
import numpy as np
def fbank_numpy(pcm):
    x=np.asarray(pcm)
    if x.ndim!=1 or x.dtype!=np.int16 or len(x)<400:raise ValueError("expected int16 mono")
    n=(len(x)+80)//160
    idx=np.arange(n)[:,None]*160-120+np.arange(400)[None,:]
    # Kaldi reflection includes boundary sample; repeated reflection safe.
    k=idx%(2*len(x));k=np.where(k>=len(x),2*len(x)-1-k,k)
    a=x[k].astype(float)/32768;a-=a.mean(1,keepdims=True);a=a-.97*np.c_[a[:,:1],a[:,:-1]]
    win=(.5-.5*np.cos(2*np.pi*np.arange(400)/399))**.85
    power=np.abs(np.fft.rfft(a*win,n=512,axis=1))**2
    mel=lambda f:1127*np.log1p(f/700)
    c=np.linspace(mel(20),mel(7600),82);f=mel(np.arange(257)*16000/512)
    weights=np.maximum(0,np.minimum((f-c[:-2,None])/(c[1:-1,None]-c[:-2,None]),(c[2:,None]-f)/(c[2:,None]-c[1:-1,None])))
    return np.log(np.maximum(power@weights.T,np.finfo(np.float32).eps)).astype(np.float32)

def fbank_native(pcm):
    import kaldi_native_fbank as k
    x=np.asarray(pcm)
    if x.ndim!=1 or x.dtype!=np.int16 or len(x)<400:raise ValueError("expected int16 mono")
    o=k.FbankOptions();o.frame_opts.samp_freq=16000;o.frame_opts.frame_length_ms=25;o.frame_opts.frame_shift_ms=10;o.frame_opts.dither=0.;o.frame_opts.snip_edges=False;o.frame_opts.preemph_coeff=.97;o.frame_opts.remove_dc_offset=True;o.frame_opts.window_type='povey';o.frame_opts.round_to_power_of_two=True;o.mel_opts.num_bins=80;o.mel_opts.low_freq=20.;o.mel_opts.high_freq=-400.;o.mel_opts.is_librosa=False;o.mel_opts.use_slaney_mel_scale=False;o.use_energy=False;o.use_power=True;o.use_log_fbank=True
    f=k.OnlineFbank(o);f.accept_waveform(16000,x.astype(np.float32)/32768);f.input_finished()
    a=np.stack([f.get_frame(i)for i in range(f.num_frames_ready)]).astype(np.float32)
    if a.shape!=((len(x)+80)//160,80)or not np.isfinite(a).all():raise ValueError("feature contract")
    return a
