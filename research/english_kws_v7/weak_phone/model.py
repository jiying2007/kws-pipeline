"""New 26-phone request-supervision model. Import performs zero neural work.

All construction and numeric routines require an explicitly supplied runtime.
Speech CTC labels are noisy native requests, not verified pronunciations. CTC
includes mutually exclusive phone gradients and latent blank alignments.
"""
from __future__ import annotations

from .format import CLASSES, PARAMETERS, need


def build_model(torch):
    """One real initialization when explicitly called by an authorized fit."""
    nn, functional = torch.nn, torch.nn.functional

    class MemoryBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(96, 96)
            self.memory = nn.Conv1d(96, 96, kernel_size=5, groups=96)
            self.dropout = nn.Dropout(p=0.1)

        def forward(self, values):
            projected = self.linear(values)
            delayed = self.memory(functional.pad(projected.transpose(1, 2), (4, 0))).transpose(1, 2)
            return self.dropout(functional.relu(values + delayed))

    class WeakPhoneFsmn(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(40, 96)
            self.layers = nn.ModuleList([MemoryBlock() for _ in range(4)])
            self.output = nn.Linear(96, CLASSES)

        def forward(self, values):
            values = self.input(values)
            for layer in self.layers:
                values = layer(values)
            return self.output(values)

    model = WeakPhoneFsmn()
    need(sum(parameter.numel() for parameter in model.parameters()) == PARAMETERS, "EXACT_NEW_46010_PARAMETER_MODEL")
    return model


def make_mel_bank(np):
    """Original 40-band HTK triangular bank, unmodified frontend geometry."""
    mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    hz = lambda value: 700.0 * (10.0 ** (value / 2595.0) - 1.0)
    bins = np.floor(513 * hz(np.linspace(mel(0.0), mel(8000.0), 42)) / 16000.0).astype(int)
    bank = np.zeros((257, 40), dtype=np.float32)
    for band in range(40):
        left, center, right = bins[band:band + 3]
        center, right = max(center, left + 1), max(right, max(center, left + 1) + 1)
        for index in range(left, min(center, 257)):
            bank[index, band] = (index - left) / float(center - left)
        for index in range(center, min(right, 257)):
            bank[index, band] = (right - index) / float(right - center)
    return bank


def extract_features(pcm, bank, torch, np):
    need(len(pcm) % 2 == 0 and 832 <= len(pcm) // 2 <= 256000, "FULL_THREE_FRAME_PCM_GEOMETRY")
    waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    signal = torch.from_numpy(waveform)
    window = torch.hann_window(400, periodic=True)
    spectrum = torch.stft(signal, n_fft=512, hop_length=160, win_length=400,
                          window=window, center=False, return_complex=True)
    power = spectrum.abs().square().transpose(0, 1)
    features = torch.log1p(power @ torch.from_numpy(bank)).cpu().numpy().astype(np.float32)
    expected = 1 + (len(waveform) - 512) // 160
    need(features.shape == (expected, 40) and expected >= 3 and np.isfinite(features).all(), "FINITE_FULL_40_MEL_FRONTEND")
    return features


def ctc_minimum_frames(target_ids):
    need(isinstance(target_ids, (list, tuple)) and target_ids
         and all(type(x) is int and 0 < x < CLASSES for x in target_ids), "NONEMPTY_NONBLANK_NATIVE_REQUEST_TARGET")
    return len(target_ids) + sum(a == b for a, b in zip(target_ids, target_ids[1:]))


def request_ctc_loss(logits, target_ids, torch):
    minimum = ctc_minimum_frames(target_ids)
    need(logits.ndim == 3 and logits.shape[0] == 1 and logits.shape[-1] == CLASSES and logits.shape[1] >= minimum,
         "FEASIBLE_NONEMPTY_WEAK_PHONE_CTC")
    frames = logits.shape[1]
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1).transpose(0, 1)
    loss = torch.nn.functional.ctc_loss(log_probs, torch.tensor(target_ids, dtype=torch.long),
                                     torch.tensor([frames], dtype=torch.long), torch.tensor([len(target_ids)], dtype=torch.long),
                                     blank=0, reduction="none", zero_infinity=False)[0] / float(frames)
    need(bool(torch.isfinite(loss)), "FINITE_WEAK_REQUEST_CTC_LOSS_NO_SILENT_ZEROING")
    return loss


def procedural_blank_loss(logits, provenance, torch):
    need(provenance == "independent_programmatic_non_speech" and logits.ndim == 3
         and logits.shape[0] == 1 and logits.shape[-1] == CLASSES, "BLANK_LOSS_ONLY_FOR_PROGRAMMATIC_NOISE")
    return -torch.nn.functional.log_softmax(logits, dim=-1)[..., 0].mean()


def procedural_pcm(seed, np):
    need(type(seed) is int and seed >= 0, "FROZEN_PROCEDURAL_SEED")
    rng = np.random.default_rng(seed)
    mode, count = seed % 3, 32000
    values = rng.normal(0.0, .03, count) if mode == 0 else rng.uniform(-.04, .04, count) if mode == 1 else np.zeros(count)
    return np.rint(np.clip(values, -.98, .98) * 32768).astype("<i2").tobytes()


def augment_pcm(raw, rng, np):
    """Frozen W1 gain/noise recipe, unchanged time length, no speech relabeling."""
    signal = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    signal *= (.75, 1.0, 1.25)[int(rng.integers(3))]
    rms = float(np.sqrt(np.mean(signal * signal)))
    signal += rng.normal(0.0, rms * 10 ** (-rng.uniform(20.0, 35.0) / 20), signal.size)
    peak = float(np.max(np.abs(signal)))
    if peak > .98:
        signal *= .98 / peak
    return np.rint(signal * 32768).astype("<i2").tobytes()
