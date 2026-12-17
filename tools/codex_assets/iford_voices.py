"""Train-only multi-voice CTC adaptation with synthetic hard negatives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import iford_cascade, npu_pair as pair, npu_r9_distill as kd

NEAR = ((3,4,3), (3,3,4), (3,4,3), (3,3,4), (1,2,3), (1,2,3), (3,4), (1,2,1,2))
BASE96 = "b0917cc68f62259a8d2110ad968ea027eaaa25b945048ab06820c4141a4d0da5"


def targets(name, label):
    voice, kind, speed, index = name.split("_")
    if voice not in ("cmn+m1","cmn+m4","cmn+f1","cmn+f4") or speed not in ("150","180","210"):
        raise ValueError("not a training voice")
    if label != {"near":0,"conversation":0,"replace":0,"k1":1,"k2":2}[kind]:
        raise ValueError("label mismatch")
    if kind == "replace":
        return [3,3,4]
    if kind == "near":
        return list(NEAR[int(index)])
    return {0:[], 1:[1,2,3,4], 2:[3,4,3,4]}[label]


def rows(groups, substitutions=False):
    used = {pair.sha(row[2]) for batch in groups.values() for row in batch}
    result = []
    for name, label, pcm in iford_cascade.speech_probes(training=True, substitutions=substitutions):
        digest = pair.sha(pcm)
        if digest in used:
            raise ValueError("duplicate voice PCM")
        used.add(digest)
        result.append((dict(name=name, pcm_sha256=digest), None, pcm, label, targets(name,label)))
    if len(result) != (288 if substitutions else 192):
        raise ValueError("incomplete synthesis")
    return result


def negative_peaks(torch, scores, reference, valid, labels):
    """Penalize only the strongest excess activation on teacher-blank negatives."""
    eligible = valid & (labels[None] == 0) & (reference[..., 0] >= .95)
    excess = (reference[..., 0] - scores[..., 0].exp()).relu()
    peak = excess.masked_fill(~eligible, 0).amax(dim=0)
    return peak.square().sum() / eligible.any(dim=0).sum().clamp_min(1)


HAO4 = "90b571c958fd4ed68afaed4ceefabde4bb17481bb06d8081bf6755f83fc210bf"


def hidden_frames(torch, rows, lengths, package, lib, graph, *, posterior=False):
    """Use the final FSMN bottleneck without exporting an extra student head."""
    import onnx
    from tools.codex_assets import iford_verify, npu_ptq
    window = iford_verify.Window(package, lib)
    model = onnx.load_from_string(pair.bound(graph, HAO4))
    name = model.graph.node[-1].input[0]
    model.graph.output.append(onnx.helper.make_tensor_value_info(
        name, onnx.TensorProto.FLOAT, [1, 140, 1, 80]))
    session = npu_ptq.session(model.SerializeToString())
    hidden = torch.zeros(len(rows), int(lengths.max()), 140)
    if posterior:
        soft = torch.zeros(len(rows), int(lengths.max()), 6)
    valid = torch.zeros(hidden.shape[:2], dtype=torch.bool)
    for i, (_, _, pcm, _, _) in enumerate(rows):
        audio = pcm + bytes(16000)
        end = max(0, len(audio)-77280)
        for start in [*range(0, end, 28800), end]:
            features, n = window.features(audio[start:start+77280])
            feed = {"features": features.transpose(0,3,1,2)}
            if posterior:
                full, y = session.run(None, feed)
                distribution = pool_syllables(torch, torch.from_numpy(full[0,:,0,:n].T))
            else:
                y, = session.run([name], feed)
            # Same 30 ms to 20 ms alignment as repeat_alignment, including latency.
            for j in range(n):
                t = round(start/640 + 1.5*j)-16
                if 0 <= t < lengths[i] and not valid[i,t]:
                    hidden[i,t] = torch.from_numpy(y[0,:,0,j].copy())
                    if posterior:
                        soft[i,t] = distribution[j]
                    valid[i,t] = True
    if not torch.isfinite(hidden).all() or not valid.any(dim=1).all():
        raise ValueError("invalid FSMN supervision")
    return (hidden, valid, soft) if posterior else (hidden, valid)


def pool_syllables(torch, logits):
    if logits.ndim!=2 or logits.size(1)!=2601 or not torch.isfinite(logits).all():
        raise ValueError("expected finite R1 logits")
    targets = logits.softmax(-1)[:,[0,1027,1401,1462,2093]]
    other = (1-targets.sum(-1,keepdim=True)).clamp_min(0)
    return torch.cat((targets, other),dim=1)


def relation_loss(torch, student, teacher, valid):
    """Compare within-utterance geometry despite different channel counts."""
    def affinity(x):
        x = torch.nn.functional.normalize(x, dim=-1)
        return x @ x.transpose(1, 2)
    pairs = valid[:, :, None] & valid[:, None, :]
    pairs = pairs.triu(diagonal=1)
    return (affinity(student)-affinity(teacher)).square()[pairs].mean()


def contrast_masks(torch, logits, lengths, replacements, *, allow_empty=False):
    """Only supervise X between the first two xiao regions of xiao-X-xiao-wo."""
    valid = torch.arange(logits.size(1))[None] < lengths[:, None]
    hard = torch.zeros_like(valid)
    for i in replacements:
        ids = logits[i, :lengths[i]].argmax(-1)
        onsets = [j for j, token in enumerate(ids.tolist())
                  if token and (not j or token != ids[j-1])]
        xiao = [j for j in onsets if ids[j] == 3]
        if len(xiao)<2 or xiao[-1]-xiao[0]<10 or not (ids[xiao[-1]+1:]==4).any():
            continue
        hard[i, xiao[0]+3:xiao[-1]] = True
    gap = logits[...,4]-logits[...,:4].amax(-1)
    hard &= valid & (gap > -2)
    if not allow_empty and not hard.any():
        raise ValueError("no competing syllables")
    return hard, valid


def fit_competitor(torch, wrapper, batch, rows, base, steps, strength):
    """Learn a competing score and fold its subtraction into the wo projection."""
    core = wrapper.core
    state = pair.bound(base/"ctc.pt", kd.REPEAT_BASE)
    core.load_state_dict(torch.load(io.BytesIO(state), map_location="cpu", weights_only=True)["state_dict"])
    wrapper.eval()
    x, lengths, labels, _, _ = batch
    indices = [i for i, r in enumerate(rows) if "_replace_" in r[0].get("name","")]
    if len(indices)!=96 or labels[indices].any():
        raise ValueError("expected 96 training substitutions")
    captured = []
    hook = core.out_proj.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        with torch.no_grad():
            logits = wrapper(x).transpose(0,1)
    finally:
        hook.remove()
    hard, valid = contrast_masks(torch, logits, lengths, indices)
    gap = logits[...,4]-logits[...,:4].amax(-1)
    anchors = valid & ~hard & (gap.abs()<5)
    positives = anchors & (labels[:,None]>0)
    hidden = torch.cat(captured)
    scale = hidden[valid].square().mean(0).sqrt().clamp_min(.1)
    features = hidden/scale
    coef = torch.zeros(features.size(-1), requires_grad=True)
    opt = torch.optim.Adam([coef], lr=.04)
    history = []
    for _ in range(steps):
        opt.zero_grad()
        other = features @ coef
        # Reduce the highest false wo in each negative, not its legitimate suffix.
        excess = (gap+1-other).masked_fill(~hard,0).relu().amax(1)
        contrast = excess[hard.any(1)].square().mean()
        protect = other[positives].square().mean() + .25*other[anchors].square().mean()
        loss = contrast + 2*protect + .1*coef.square().sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([coef], 10, error_if_nonfinite=True)
        opt.step()
        history.append(float(loss.detach()))
    with torch.no_grad():
        core.out_proj.weight[4].sub_(strength*coef/scale)
    return history, dict(strategy="wo-contrast", repeat_base=kd.REPEAT_BASE,
                         strength=strength, trainable=coef.numel(), hard_frames=int(hard.sum()),
                         hard_clips=int(hard.any(1).sum()), positive_frames=int(positives.sum()))


def fit(torch, wrapper, batch, base, steps, count, depth, *, wide=None, mentor=None,
        hidden=None):
    import torch.nn.functional as F
    x, lengths, labels, tokens, sizes = batch
    core = wrapper.core
    def restore(net, directory, digest):
        raw = pair.bound(directory/"ctc.pt", digest)
        net.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["state_dict"])
    if wide:
        restore(core, wide, BASE96)
        restore(mentor.core, base, kd.REPEAT_BASE)
        mentor.eval()
    else:
        restore(core, base, kd.REPEAT_BASE)
    wrapper.eval()
    first = len(x)-count
    # Keep the original posterior on every valid clean, scene and joined frame.
    with torch.no_grad():
        teacher = mentor(x).softmax(-1) if wide else wrapper(x[:first]).softmax(-1)
    params = kd.repeat_parameters(core, depth)
    if depth == len(core.blocks):
        core.in_proj.requires_grad_(True)
        params = list(core.parameters())
    opt = torch.optim.AdamW(params, lr=.0003, weight_decay=0.)
    rng = torch.Generator().manual_seed(1701)
    histories = []
    full = torch.nn.utils.rnn.pad_sequence(tokens.split(sizes.tolist()),batch_first=True)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        old = torch.randperm(first, generator=rng)[:24]
        pos = (labels[first:] > 0).nonzero().flatten()+first
        neg = (labels[first:] == 0).nonzero().flatten()+first
        new = torch.cat([v[torch.randperm(len(v), generator=rng)[:16]] for v in (pos,neg)])
        idx = torch.cat([old,new])
        n = int(lengths[idx].max())
        if hidden is not None:
            captured = []
            hook = core.out_proj.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
            try:
                scores = wrapper(x[idx,:n]).log_softmax(-1)
            finally:
                hook.remove()
        else:
            scores = wrapper(x[idx,:n]).log_softmax(-1)
        valid = torch.arange(n)[:,None] < lengths[old][None]
        original = teacher[:n,old]
        divergence = F.kl_div(scores[:,:len(old)],original,reduction="none").sum(-1)
        anchor = ((1+4*(1-original[...,0]))*divergence)[valid].mean()
        cost = F.ctc_loss(scores[:,len(old):], full[new], lengths[new], sizes[new], reduction="none")
        # Balance full words and partial negatives, including blank-only conversations.
        objective = (cost/sizes[new].clamp_min(3)).mean()
        if wide:
            # The mentor preserves old alignments. New positives keep CTC freedom.
            mask = torch.arange(n)[:, None] < lengths[idx][None]
            penalty = negative_peaks(torch, scores, teacher[:n, idx], mask, labels[idx])
            loss = objective + 12*anchor + 4*penalty
        else:
            loss = objective+12*anchor
        if hidden is not None:
            features, mask = hidden
            relation = relation_loss(torch, torch.cat(captured), features[idx,:n], mask[idx,:n])
            loss = loss + 20*relation
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        opt.step()
        histories.append(float(loss.detach()))
    recipe = dict(strategy="voice-ctc", repeat_base=kd.REPEAT_BASE, voice_count=count,
                  depth=depth, lr=.0003, anchor=12, trainable=sum(p.numel() for p in params))
    if wide:
        recipe.update(strategy="voice-ctc96", channels=96, base96=BASE96, negative_peak=4)
    if hidden is not None:
        recipe.update(fsmn_graph=HAO4, hidden_channels=140, relation_weight=20,
                      aligned_frames=int(hidden[1].sum()))
    return histories, recipe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.dry_run and (not args.output or args.output.exists()):
        p.error("provide fresh --output")
    import torch
    from tools.codex_assets import pcr02_r1_partial as asr
    torch.set_num_threads(1)
    cmd = asr.recognizer(ROOT/"build")
    groups, _ = pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    batch = rows(groups)
    if args.dry_run:
        print("train-only synthesized rows", len(batch))
        return
    def inspect(row):
        item, _, pcm, label, _ = row
        decoded = asr.recognize(cmd, pcm)
        return dict(item, label=label, decoded=decoded)
    with ThreadPoolExecutor(3) as pool:
        audit = list(pool.map(inspect, batch))
    with args.output.open("x") as out:
        json.dump(dict(engine="zipformer-ctc-zh-int8-2025-07-03", split="train", rows=audit), out, ensure_ascii=False)


if __name__ == "__main__":
    main()
