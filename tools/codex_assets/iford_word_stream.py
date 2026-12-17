"""Research-only streaming word and syllable network trained on synthetic targets."""
import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
DILATIONS = (1, 2, 4, 8, 16, 32)
HISTORY = 2 * sum(DILATIONS)


def network(torch, width=64):
    nn = torch.nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv1d(32, width, 1), nn.ReLU())
            self.blocks = nn.ModuleList(
                nn.Sequential(nn.Conv1d(width, width, 3, dilation=d), nn.ReLU(),
                              nn.Conv1d(width, width, 1)) for d in DILATIONS)
            self.words = nn.Conv1d(width, 3, 1)
            self.phones = nn.Conv1d(width, 6, 1)

        def forward(self, frames):
            x = self.stem(frames)
            for d, block in zip(DILATIONS, self.blocks):
                x = (x[:, :, 2*d:] + block(x)).relu()
            return torch.cat((self.words(x), self.phones(x)), 1)

    return Encoder()


def training_data(torch, package, source):
    from tools.codex_assets import iford_six as s
    groups, _ = s.pair.corpus(ROOT / "build/data-publish/kws-data-20260930")
    rows, _, _ = s.r7.enrich(groups, *s.r7.scenes.load(ROOT/"build"), "broad")
    rows.extend(s.v.rows(groups, True))
    head = json.loads(s.pair.bound(source/"acoustic2/competition.json", s.HEAD))
    if [s.pair.sha(r[2]) for r in rows] != head["pcm"]:
        raise ValueError("unexpected training split")
    s.weak_repeats(torch, rows)
    _, lengths, labels, _, _ = s.pair.acoustic(torch, rows)
    _, valid, soft = s.v.hidden_frames(torch, rows, lengths, package, source/"class21.so",
                                       source/"adapt.onnx", posterior=True)
    items = []
    for i, (_, _, pcm, word, _) in enumerate(rows):
        signal = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()/32768
        active = (signal.abs() > .08*signal.abs().max()).nonzero()
        end = int(active[-1].item())//320 if len(active) else int(lengths[i])-1
        items.append((signal, word, end, soft[i]*valid[i, :, None], s.pair.sha(pcm)))
    print("training views", labels.bincount().tolist(), flush=True)
    return items


def fit(torch, items, steps, seed, enhance=False):
    from frontend import features
    F = torch.nn.functional
    rng = random.Random(seed)
    model = network(torch)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
    groups = [[r for r in items if r[1] == k] for k in (0, 1, 2)]
    # Each example has a complete causal history. No padding flush between clips.
    length = HISTORY + 144

    def stream():
        signal = torch.zeros(length*320+80)
        events = torch.zeros(length, dtype=torch.long)
        phones = torch.zeros(length, 6)
        start = -rng.randrange(80)
        while start < length:
            x, k, end, targets, _ = rng.choice(groups[rng.choice((0, 0, 1, 2))])
            if enhance:
                speed = rng.uniform(.82, 1.18)
                x = F.interpolate(x[None, None], size=round(len(x)/speed),
                                  mode="linear", align_corners=False).flatten()
                end = round(end/speed)
                targets = F.interpolate(targets.T[None], size=round(len(targets)/speed),
                                        mode="nearest")[0].T
            n = min(len(x), (length-start)*320)
            offset = max(0, -start)
            if n > offset*320:
                signal[(start+offset)*320:start*320+n] = x[offset*320:n]*rng.uniform(.2, 1.15)
                count = min(n//320, len(targets))
                if count > offset:
                    phones[start+offset:start+count] = targets[offset:count]
                if k and start+end >= 3:
                    events[start+end-3:start+end+9] = k
            start += (len(x)+319)//320 + rng.randrange(31)
        if rng.random() < .65:
            signal += torch.randn_like(signal)*10**rng.uniform(-4.5, -2.1)
        return features(signal.clamp(-1, 1)).T, events[HISTORY:], phones[HISTORY:]

    losses = []
    for step in range(steps):
        x, y, aux = [torch.stack(a) for a in zip(*(stream() for _ in range(12)))]
        logits = model(x)
        word = F.cross_entropy(logits[:, :3], y, weight=torch.tensor([1., 8., 8.]))
        dist = -(logits[:, 3:].log_softmax(1).transpose(1, 2)*aux).sum(-1)
        weights = aux.sum(-1) + 8*aux[:, :, 1:].sum(-1)
        loss = word + .4*(dist*weights).sum()/weights.sum().clamp_min(1)
        if enhance:
            # Mine false peaks only away from weakly aligned word boundaries.
            far = F.max_pool1d((y != 0).float()[:, None], 21, 1, 10)[:, 0] == 0
            bg = -logits[:, :3].log_softmax(1)[:, 0]
            loss = loss + .25*(bg*far).topk(6, dim=1).values.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 50 == 0 or step == steps-1:
            losses.append([step, float(loss.detach())])
    return model.eval(), losses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--source", type=Path, default=ROOT/"build/iford-model21/research")
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=1212)
    p.add_argument("--enhance", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.steps < 1 or (not a.dry_run and (not a.output or a.output.exists())):
        p.error("positive steps and fresh output required")
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    rows = training_data(torch, a.package, a.source)
    if a.dry_run:
        return
    model, losses = fit(torch, rows, a.steps, a.seed, a.enhance)
    a.output.mkdir(parents=True)
    torch.save(model.state_dict(), a.output/"word.pt")
    torch.onnx.export(model, torch.zeros(1, 32, HISTORY+2), a.output/"word.onnx",
                      opset_version=13, input_names=["frames"], output_names=["logits"])
    info = dict(seed=a.seed, steps=a.steps, enhance=a.enhance, losses=losses, pcm=[r[-1] for r in rows],
                parameters=sum(v.numel() for v in model.parameters()))
    (a.output/"train.json").write_text(json.dumps(info))
    print(info["parameters"], losses)


if __name__ == "__main__":
    main()
