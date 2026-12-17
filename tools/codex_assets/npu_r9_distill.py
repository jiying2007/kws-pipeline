"""Train-only multi-teacher distillation into the unchanged 1212 graph."""
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEACHERS = (
    ("npu-r4-noise-1212", "30244c84d976f00f51d9525c9cadeb29e6df67ca0d982c2035501ae1820aea62"),
    ("npu-r7/v3-broad1212", "2c791468fb3abe569e3837bf6c4a51ab8870aa89a233a2c2abc77b2404d43c6a"),
    ("npu-r8/joint-tail24-media", "3e4d12dc71649fc7671c744cf5c09747a56042165780a1ad11efbc5eacd98571"),
)


def target(torch, predictions, lengths, labels, strategy):
    import torch.nn.functional as F
    base, first, second = predictions
    valid = torch.arange(len(base))[:, None] < lengths[None]
    # Auxiliary training targets can use future context. Inference remains causal.
    if strategy in ("aligned", "prefix"):
        nearby = F.max_pool1d(first.masked_fill(~valid[..., None], 0).permute(1, 2, 0),
                              11, stride=1, padding=5).permute(2, 0, 1)
        evidence = torch.minimum(nearby[..., 1:], second[..., 1:])
        strength = evidence.sum(-1, keepdim=True)
        aux = torch.cat([1-strength, evidence], dim=-1)
    elif strategy == "mean":
        aux = (first + second)*0.5
    else:
        raise ValueError("unknown distillation strategy")
    # Only transfer complementary predictions to positive training scenes.
    selected = (torch.arange(len(labels)) >= 30) & (labels > 0)
    if strategy == "prefix":
        selected &= labels == 1
    if not selected.any():
        raise ValueError("no positive scenes")
    teacher = torch.where(selected[None, :, None], (base+aux)*0.5, base)
    if not torch.isfinite(teacher).all() or teacher.min() < -1e-6:
        raise ValueError("invalid teacher probabilities")
    return teacher.clamp_min(0), valid


R1 = "9612a9cb6b7bb9003752186a6210020ea4e70b81d52abeb5771d1d62fa514437"


def fsmn_peaks(torch, rows, package, lib, graph):
    from tools.codex_assets import iford_verify, npu_pair, npu_ptq
    window = iford_verify.Window(package, lib)
    session = npu_ptq.session(npu_pair.bound(graph, R1))
    peaks = torch.zeros(len(rows), 2)
    for i, (_, _, pcm, label, _) in enumerate(rows):
        if label != 1:
            continue
        audio = pcm + bytes(16000)
        end = max(0, len(audio)-38640*2)
        for start in [*range(0, end, 28800), end]:
            x, n = window.features(audio[start:start+38640*2])
            y = session.run(None, {"features": x.transpose(0, 3, 1, 2)})[0][0, :, 0, :n].T
            posterior = torch.from_numpy(y).softmax(-1)
            peaks[i] = torch.maximum(peaks[i], posterior[:, [1027, 1401]].amax(0))
    if not torch.isfinite(peaks).all():
        raise ValueError("invalid FSMN posterior")
    return peaks


def prefix_peaks(prob, valid):
    # Teacher and student use different frame rates and CTC emission delays.
    return prob[..., 1:3].masked_fill(~valid[..., None], 0).amax(0)


WIDE_BASE = "26c8bf35e22141969ad021b8098e06aa6fea191dd0ffd23e4781af16aa152c52"
REPEAT_BASE = "b52b32b023769641cf19b44e6737f967a9cd44863e00740e15390cea135f41e7"


def repeat_alignment(torch, pcm, window, session):
    """Keep one complete ordered teacher path. Map 30 ms emissions to 20 ms student frames."""
    audio = pcm + bytes(16000)
    end = max(0, len(audio)-77280)
    best = []
    for start in [*range(0, end, 28800), end]:
        x, n = window.features(audio[start:start+77280])
        y = session.run(None, {"features": x.transpose(0, 3, 1, 2)})[0][0, :, 0, :n].T
        prob = torch.from_numpy(y).softmax(-1)
        if not torch.isfinite(prob).all():
            raise ValueError("nonfinite repeat teacher")
        path = []
        previous = 0
        for i, token in enumerate(prob.argmax(1).tolist()):
            if token and token != previous and (not path or path[-1][0] != token):
                path.append((token, round(start/640 + 1.5*i)-16, float(prob[i, token])))
            previous = token
        for j in range(3, len(path)):
            seq = path[j-3:j+1]
            if [p[0] for p in seq] != [1462, 2093, 1462, 2093]:
                continue
            if seq[0][1] < 0 or seq[-1][1]*640 >= len(pcm):
                continue
            if not best or min(p[2] for p in seq) > min(p[2] for p in best):
                best = seq
    return best


def repeat_views(torch, groups, rows, package, lib, graph, *, weak_xiao=False):
    import torch.nn.functional as F
    from tools.codex_assets import iford_verify, npu_pair, npu_ptq
    window = iford_verify.Window(package, lib)
    session = npu_ptq.session(npu_pair.bound(graph, R1))
    used = {npu_pair.sha(r[2]) for split in groups.values() for r in split}
    used.update(npu_pair.sha(r[2]) for r in rows)
    additions = []
    for row, _, pcm, label, tokens in groups["train"]:
        if label != 2:
            continue
        path = repeat_alignment(torch, pcm, window, session)
        if not path:
            continue
        x = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
        def stretch(signal, rate):
            return F.interpolate(signal[None, None], size=round(len(signal)/rate),
                                 mode="linear", align_corners=False).flatten()
        # Compress the first wo and inter-word transition without cutting the second xiao.
        a = max(0, path[1][1]*320-640)
        b = min(len(x), path[2][1]*320)
        weak = x.clone()
        weak[a:b] *= 1-.86*torch.hann_window(b-a, periodic=False).sqrt()
        rng = torch.Generator().manual_seed(int(row["file_sha256"][:8],16))
        noise = torch.randn(len(x), generator=rng)*x.square().mean().sqrt()
        variants = []
        if weak_xiao:
            center = path[2][1]*320
            radius = min(1280, center, len(x)-center,
                         160*(path[3][1]-path[1][1]))
            if radius >= 160:
                soft = x.clone()
                soft[center-radius:center+radius] *= 1-.9*torch.hann_window(2*radius, periodic=False)
                variants.extend([("soft_xiao", soft), ("soft_fast", stretch(soft, 1.12)),
                                 ("soft_slow_noise", stretch(soft+noise*.15, .92))])
        for name, signal in (*variants, ("slow", stretch(x, .88)), ("fast", stretch(x, 1.16)),
                             ("linked", torch.cat([x[:a], stretch(x[a:b], 1.65), x[b:]])),
                             ("weak_noise", weak+noise*.25), ("linked_fast", stretch(x+noise*.1,1.08)),
                             ("weak_wo", weak), ("weak_fast", stretch(weak, 1.09))):
            if len(signal)>400+254*320:
                continue
            raw = signal.round().clamp(-32768,32767).short().numpy().tobytes()
            digest = npu_pair.sha(raw)
            if digest in used:
                raise ValueError("duplicate repeat view")
            used.add(digest)
            additions.append((name, row["file_sha256"], digest))
            projected = []
            for token, center, score in path:
                sample = center*320
                if name == "linked":
                    if sample >= b:
                        sample += len(signal)-len(x)
                    elif sample > a:
                        sample = a+(sample-a)/1.65
                else:
                    sample *= len(signal)/len(x)
                projected.append((token, round(sample/320), score))
            rows.append((dict(row, repeat_path=projected), None, raw, label, tokens))
    if not additions:
        raise ValueError("no aligned repeat sources")
    return additions


def repeat_parameters(core, blocks):
    if not 0 <= blocks <= len(core.blocks):
        raise ValueError("invalid repeat block count")
    core.requires_grad_(False)
    core.out_proj.requires_grad_(True)
    if blocks:
        for layer in list(core.blocks)[-blocks:]:
            layer.requires_grad_(True)
    return [p for p in core.parameters() if p.requires_grad]


def fit_repeat(torch, wrapper, batch, rows, base, steps, package, lib, graph, *, realign=False, blocks=0):
    import torch.nn.functional as F
    from tools.codex_assets import iford_verify, npu_pair, npu_ptq
    raw = npu_pair.bound(base/"ctc.pt", REPEAT_BASE)
    core = wrapper.core
    core.load_state_dict(torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")["state_dict"])
    wrapper.eval()
    core.requires_grad_(False)
    x, lengths, labels, tokens, sizes = batch
    window = iford_verify.Window(package, lib)
    session = npu_ptq.session(npu_pair.bound(graph, R1))
    with torch.no_grad():
        teacher = wrapper(x).softmax(-1)
        valid = torch.arange(len(teacher))[:, None] < lengths[None]
        points = []
        aligned = 0
        for i, row in enumerate(rows):
            if labels[i] != 2:
                continue
            path = row[0].get("repeat_path") or repeat_alignment(torch, row[2], window, session)
            if realign and "repeat_path" in row[0]:
                actual = repeat_alignment(torch, row[2], window, session)
                if actual and all(abs(a[1]-b[1]) <= 5 for a,b in zip(actual,path)):
                    path = actual
                    aligned += 1
            for j, (_, center, strength) in enumerate(path):
                token = 3+j%2
                start = max(0, center-4)
                stop = min(int(lengths[i]), center+9)
                if realign:
                    # Do not assign a neighbouring syllable's peak twice.
                    if j:
                        start = max(start, (path[j-1][1]+center)//2+1)
                    if j+1 < len(path):
                        stop = min(stop, (center+path[j+1][1])//2+1)
                if strength < .65 or stop <= start:
                    continue
                at = start+int(teacher[start:stop,i,token].argmax())
                if teacher[at,i,token] < strength and teacher[at,i,token] < .98:
                    points.append((at, i, token, strength))
    if not points:
        raise ValueError("no supported weak syllables")
    at, idx, tok, strength = map(torch.tensor, zip(*points))
    params = repeat_parameters(core, blocks)
    opt = torch.optim.AdamW(params, lr=.00002, weight_decay=0)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = wrapper(x)
        divergence = F.kl_div(logits.log_softmax(-1), teacher, reduction="none").sum(-1)
        preserve = ((1+4*(1-teacher[...,0]))*divergence)[valid].mean()
        weak = logits.softmax(-1)[at,idx,tok]
        loss = preserve + F.mse_loss(weak, strength)
        if blocks:
            # Anchor both words and blank-only negatives while adapting hidden layers.
            loss = loss + .1*F.ctc_loss(logits.log_softmax(-1), tokens, lengths, sizes)
        loss.backward()
        for p in core.out_proj.parameters():
            p.grad[:3].zero_()
        torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    updated = sum(p.numel() for p in params)-3*(core.out_proj.in_features+1)
    return losses, dict(strategy="fsmn", repeat_base=REPEAT_BASE, trainable=updated, lr=.00002,
                        repeat_blocks=blocks, ctc_weight=.1 if blocks else 0.,
                        weak_xiao=realign, realigned_views=aligned,
                        repeat_rows=len(set(idx.tolist())), repeat_targets=len(points),
                        repeat_by_token=[int((tok == k).sum()) for k in (3,4)],
                        projected_targets=sum("repeat_path" in rows[i][0] for i in idx.tolist()))


def negative_targets(teacher, valid, labels):
    """Mine one weak link per negative from the frozen training predictions."""
    peaks, frames = teacher[..., 1:3].masked_fill(~valid[..., None], -1).max(0)
    strength, token = peaks.min(1)
    rows = ((labels == 0) & (strength > 0) & strength.isfinite()).nonzero().flatten()
    if not len(rows):
        raise ValueError("no valid training negatives")
    rows = rows[strength[rows].argsort(descending=True, stable=True)[:8]]
    return frames[rows, token[rows]], rows, token[rows]+1


def fit(torch, wrapper, batch, strategy, steps, peaks=None, wide_base=None, hard_negatives=False):
    import torch.nn.functional as F
    from tools.codex_assets import npu_pair
    x, lengths, labels, _, _ = batch
    if hard_negatives and strategy != "fsmn":
        raise ValueError("hard negatives require FSMN distillation")
    core = wrapper.core
    channels = core.out_proj.in_features
    if wide_base is not None and (strategy != "fsmn" or channels != 128):
        raise ValueError("wide base requires a 128-channel FSMN student")
    wrapper.eval()
    outputs = []
    with torch.no_grad():
        teachers = TEACHERS[:1] if strategy == "fsmn" else TEACHERS
        if wide_base is not None:
            teachers = (("c128", WIDE_BASE),)
        for name, digest in teachers:
            directory = wide_base if wide_base is not None else ROOT/"build"/name
            raw = npu_pair.bound(directory/"ctc.pt", digest)
            ckpt = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
            # R7/R8 predate the arm field in the scene training checkpoint.
            if (ckpt["catalog_sha256"] != npu_pair.CATALOG or ckpt.get("arm", "ctc") != "ctc"
                    or ckpt["product_export_compatible"] is not False
                    or tuple(ckpt["state_dict"]["out_proj.weight"].shape) != (5, channels)):
                raise ValueError("incompatible teacher")
            core.load_state_dict(ckpt["state_dict"])
            if not outputs:
                initial = ckpt["state_dict"]
            outputs.append(wrapper(x).softmax(-1))
        core.load_state_dict(initial)
        info = {}
        if strategy == "fsmn":
            teacher = outputs[0]
            valid = torch.arange(len(teacher))[:, None] < lengths[None]
            hard = (labels[:, None] == 1) & (peaks > .8) & (peaks > prefix_peaks(teacher, valid))
            if not hard.any():
                raise ValueError("no supported prefix targets")
            info.update(hard_tokens=int(hard.sum()), hard_rows=int(hard.any(1).sum()))
            if hard_negatives:
                frames, rows, tokens = negative_targets(teacher, valid, labels)
                info.update(negative_rows=rows.tolist(), negative_weight=.02)
        else:
            teacher, valid = target(torch, outputs, lengths, labels, strategy)
    core.requires_grad_(False)
    prefix = strategy in ("prefix", "fsmn")
    if not prefix:
        core.blocks[-1].requires_grad_(True)
    core.out_proj.requires_grad_(True)
    params = [p for p in core.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00008, weight_decay=0)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = wrapper(x)
        divergence = F.kl_div(logits.log_softmax(-1), teacher, reduction="none").sum(-1)
        weight = 1 + 4*(1-teacher[..., 0])
        loss = (weight*divergence)[valid].mean()
        if strategy == "fsmn":
            student = prefix_peaks(logits.softmax(-1), valid)
            loss = loss + F.mse_loss(student[hard], peaks[hard])
            if hard_negatives:
                margin = logits[frames, rows, tokens] - logits[frames, rows, 0]
                loss = loss + info["negative_weight"] * F.softplus(margin).mean()
        loss.backward()
        if prefix:
            # Only ni/hao can change. Keep blank and shared xiao/wo logits fixed.
            for p in params:
                p.grad[0].zero_()
                p.grad[3:].zero_()
        torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    updated = 2*(core.out_proj.in_features+1) if prefix else sum(p.numel() for p in params)
    return losses, dict(strategy=strategy, teachers=teachers, lr=0.00008, trainable=updated, **info)
