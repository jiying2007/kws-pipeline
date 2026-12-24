"""Deterministic 16 kHz mono PCM16 Kaldi-style log-Mel frontend.

Published Whistle recipe uses signed PCM16 with 80 filterbanks. Dither=0
is an explicit deterministic research variant; no claim of bit parity
with Kaldi's stochastic dither. Existing audio only, no synthesis.
"""
import subprocess
import numpy as np

def read_pcm16(path):
    data=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-f','s16le','-acodec','pcm_s16le','-ar','16000','-ac','1','-'],timeout=20)
    if len(data)%2 or len(data)<800:raise ValueError('invalid or short PCM16')
    return data

def fbank_pcm16(data,dither=0.,seed=0):
    import torch
    import torchaudio
    if not isinstance(data,bytes) or len(data)%2 or len(data)<800 or dither not in (0.,1.):raise ValueError('invalid PCM16 or dither')
    x=np.frombuffer(data,dtype='<i2').astype(np.float32)
    # Preserve caller RNG state for deterministic diagnostic dither.
    with torch.random.fork_rng(devices=[]):
        if dither:torch.manual_seed(seed)
        z=torchaudio.compliance.kaldi.fbank(torch.from_numpy(x)[None],num_mel_bins=80,sample_frequency=16000.,frame_length=25.,frame_shift=10.,dither=dither,use_energy=False,snip_edges=True,subtract_mean=False,window_type='povey',preemphasis_coefficient=.97,low_freq=20.,high_freq=0.)
    if z.ndim!=2 or z.shape[1]!=80 or not torch.isfinite(z).all():raise ValueError('invalid feature shape')
    return z
