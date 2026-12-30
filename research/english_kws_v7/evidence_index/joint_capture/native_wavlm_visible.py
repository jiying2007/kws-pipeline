"""Offline research WavLM encoder with bounded physical availability, not deployment."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from transformers import WavLMConfig,WavLMModel
from causal_blocks import windows
def load_encoder(config_path,weight_path,expected_sha256):
    """Load only the exact approved local tensor checkpoint, no network or remote code."""
    weight_path=Path(weight_path)
    with weight_path.open('rb')as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected_sha256:raise ValueError('weight hash mismatch')
    m=WavLMModel(WavLMConfig.from_json_file(str(config_path)))
    m.load_state_dict(torch.load(weight_path,map_location='cpu',weights_only=True),strict=True)
    if m.config.conv_stride!=[5,2,2,2,2,2,2] or m.config.conv_kernel!=[10,3,3,3,3,2,2]:raise ValueError('unexpected physical geometry')
    return m.eval().requires_grad_(False)
@torch.inference_mode()
def encode_windows(model,pcm_windows,layers=(6,12),normalize_waveform=False):
    """Native 16kHz PCM scaling; optional window-only normalization is a diagnostic.
    Use only the last four outputs after the entire 5200-sample window is visible.
    """
    w=np.asarray(pcm_windows)
    if w.ndim!=2 or w.shape[1]!=5200 or not np.isfinite(w).all():raise ValueError('bad visible windows')
    x=w.astype(np.float32)/32768.
    if normalize_waveform:x=(x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-7)
    z=model(torch.tensor(x),output_hidden_states=True,return_dict=True)
    if z.last_hidden_state.shape[1]!=16:raise ValueError('unexpected output geometry')
    return {i:z.hidden_states[i][:,-4:].numpy().copy().reshape(-1,z.hidden_states[i].shape[-1])for i in layers}
def stream_windows(pcm):
    return windows(pcm,block=4,context=16)
