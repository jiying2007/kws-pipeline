"""Phoneme-aligned hidden representations for an offline pronunciation observer."""
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

# A broad alternative is allowed at each contrast position for every input.
# No target or speaker metadata enter the alignment.
M_SLOTS = ((22,), (27,), (9, 36), (30, 45), (33, 9), (8, 26))
V_SLOTS = ((22,), (27,), (24, 44), (8, 26), (38, 10), (6, 25), (36,))
MODEL_SHA = '433893a6b1e92b1b1cea383c616a7b58e82b6947c91bf7270896ca61237ce49e'
CONFIG_SHA = 'e32d0e11a12eac9b238f62f240454dd689aaa552cc384a13d63101f8a72669d1'


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_encoder(assets):
    import torch
    from transformers import Wav2Vec2ForCTC

    assets = Path(assets)
    for name, expected in [('model.safetensors', MODEL_SHA), ('config.json', CONFIG_SHA)]:
        if digest(assets / name) != expected:
            raise ValueError(f'English phoneme model changed: {name}')
    torch.set_num_threads(1)
    return Wav2Vec2ForCTC.from_pretrained(
        assets, use_safetensors=True, local_files_only=True, attn_implementation='eager'
    ).eval()


def normalized_rows(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def occupancy(logits, groups):
    # Forward/backward in a CTC lattice, allowing distinct phones across adjacent slots.
    # Both templates have disjoint adjacent phone sets.
    t = len(logits)
    emissions = np.zeros((t, 2 * len(groups) + 1))
    for i, phones in enumerate(groups):
        emissions[:, 2*i+1] = np.logaddexp.reduce(logits[:, phones], axis=1) - logits[:, 47]
    f = np.full_like(emissions, -np.inf)
    b = f.copy()
    f[0, :2] = emissions[0, :2]
    b[-1, -2:] = 0
    for i in range(1, t):
        old = f[i-1]
        nxt = np.logaddexp(old, np.r_[-np.inf, old[:-1]])
        nxt[3::2] = np.logaddexp(nxt[3::2], old[1:-2:2])
        f[i] = emissions[i] + nxt
    for i in range(t-2, -1, -1):
        old = b[i+1] + emissions[i+1]
        nxt = np.logaddexp(old, np.r_[old[1:], -np.inf])
        nxt[1:-2:2] = np.logaddexp(nxt[1:-2:2], old[3::2])
        b[i] = nxt
    occ = (f+b)[:, 1::2].T
    return np.exp(occ - np.logaddexp.reduce(occ, axis=1, keepdims=True))


def encode(net, pcm, expected_logits_sha=None):
    import torch

    if pcm.dtype != np.int16 or pcm.ndim != 1 or len(pcm) < 400:
        raise ValueError('canonical mono int16 audio required')
    x = pcm.astype('f') / 32768
    x = (x-x.mean()) / np.sqrt(x.var()+1e-7)
    with torch.inference_mode():
        ret = net(torch.from_numpy(x)[None, :], output_hidden_states=True)
    z = ret.logits[0].numpy()
    if expected_logits_sha and hashlib.sha256(z.astype('<f4').tobytes()).hexdigest() != expected_logits_sha:
        raise ValueError('English observer logits did not replay exactly')
    T = len(z)
    if T < 7:
        raise ValueError('insufficient frames for the longer enrolled form')
    grid = np.arange(T)
    # Six evenly spaced, overlapping windows retain full-word order, even for open speech.
    u = (grid+0.5)/T
    windows = [np.exp(-0.5*((u-c)/0.115)**2) for c in np.linspace(.08,.92,6)]
    for groups in (M_SLOTS,V_SLOTS):
        posterior = occupancy(z.astype('d'), groups)
        for w in posterior[2:]:
            # Include immediately surrounding frames to retain transitions into/out of a phone.
            windows.append(np.convolve(w, np.array([.13,.22,.30,.22,.13]), mode='same'))
    weights = np.stack(windows)
    weights /= weights.sum(axis=1, keepdims=True)
    layers = [normalized_rows(weights @ ret.hidden_states[i][0].numpy()).astype('f') for i in (6,9,12)]
    return np.stack(layers)


def read_pcm(path):
    with wave.open(str(path),'rb') as f:
        if f.getparams()[:3] != (1,2,16000):
            raise ValueError('expected 16 kHz mono PCM16')
        return np.frombuffer(f.readframes(f.getnframes()), '<i2')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    for key in ('assets','manifest','output'): p.add_argument(key,type=Path)
    a = p.parse_args()
    rows = json.loads(a.manifest.read_text())
    # Only anonymous wave inputs and already sealed English logits hashes are needed.
    net = load_encoder(a.assets)
    values = []
    for i,r in enumerate(rows):
        pcm = read_pcm(r['wav'])
        if hashlib.sha256(pcm.tobytes()).hexdigest() != r['pcm_sha256']:
            raise ValueError('PCM identity mismatch')
        values.append(encode(net,pcm,r['english_sha256']))
        if (i+1)%100==0: print('encoded',i+1,flush=True)
    np.savez(a.output,features=np.stack(values),ids=np.array([r['id'] for r in rows]))
