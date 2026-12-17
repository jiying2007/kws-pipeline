"""Train a causal word head with paired S02 consistency and weight-only INT8 QAT."""
import argparse
import json
from pathlib import Path
from tools.codex_assets import iford_prefix48 as prev, iford_negatives49
from tools.codex_assets.iford_align49 import align, waves

torch, F, tp = prev.torch, prev.F, prev.tp
ROOT = tp.inc.ROOT / "build"


def pair_index(fp, sim):
    def bounds(x):
        return torch.where(x[:, -2].abs().sum(1) == 0)[0].tolist() + [len(x)]
    a, b = bounds(fp), bounds(sim)
    if len(a)-1 != 4*(len(b)-1) or (len(b)-1)%2 or a[0] or b[0]:
        raise ValueError("invalid view count")
    index = []
    for i, (lo, hi) in enumerate(zip(b, b[1:])):
        j = (i//2)*8+i%2
        if a[j+1]-a[j] != hi-lo:
            raise ValueError("unpaired chunks")
        index.extend(range(a[j], a[j+1]))
    return torch.tensor(index, dtype=torch.long)


def quant(w):
    scale = w.detach().abs().amax(1, keepdim=True).clamp_min(1e-8)/127
    rounded = (w/scale).round().clamp(-127,127)*scale
    return w + (rounded-w).detach()


def forward(net, x, qat):
    def linear(layer, a):
        return F.linear(a, quant(layer.weight) if qat else layer.weight, layer.bias)
    z = linear(net.project, x).relu()
    return linear(net.output, linear(net.combine, z.flatten(1)).relu()), z[:, -1]


def prepare(package):
    base = ROOT/"iford-gate46"
    data, hashes = prev.load_views(base)
    rows = waves()
    info = json.loads((ROOT/"iford-teacher32/targets/teachers.json").read_text())
    if [r[-1] for r in rows] != info["pcm"]:
        raise ValueError("wrong training split")
    lengths, parts = [], []
    for name in ("large","weak","s02"):
        x, y, *_ = torch.load(base/(name+".pt"), weights_only=True, map_location="cpu")
        lengths.append(align(x, y, rows, info, name))
        parts.append(x)
    fp = pair_index(parts[0], parts[2])
    sim = torch.arange(len(fp)) + len(parts[0])+len(parts[1])
    for field in (data[1], data[3], data[4], torch.cat(lengths)):
        if not torch.equal(field[fp], field[sim]):
            raise ValueError("unaligned teacher targets")
    data = iford_negatives49.append(data, package)
    hashes["confusable119"] = tp.sha256((ROOT/"himia-hardneg-20260928/real-hardneg-accepted.jsonl").read_bytes()).hexdigest()
    length = F.pad(torch.cat(lengths), (0, len(data[1])-sum(map(len, lengths))))
    return data, length, fp, sim, hashes


def train(data, length, fp, sim, seed, mode):
    torch.manual_seed(seed)
    x, y, hidden, phone, valid, large = data
    mean, std = x[:, -1].mean(0), x[:, -1].std(0).clamp_min(.06)
    x = ((x-mean)/std).clamp(-6,6)
    hidden = hidden-hidden[large].mean(0)
    ids = [torch.where(y == k)[0] for k in range(3)]
    pairs = [torch.where(y[sim] == k)[0] for k in range(3)]
    net = tp.Temporal()
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 500)
    for step in range(500):
        qat = mode == "qat" and step >= 80
        b = torch.cat([a[torch.randint(len(a),(n,))] for a,n in zip(ids,(256,48,48))])
        batch = x[b]+.055*torch.randn_like(x[b])
        logits, z = forward(net, batch, qat)
        ce = F.cross_entropy(logits, y[b], reduction="none")
        loss = ce.mean()+.35*ce[:256].topk(32).values.mean()
        loss += .45*F.cross_entropy(logits[256:,1:], y[b][256:]-1)
        lengths = length[b[256:]]
        use = lengths > 0
        if use.any():
            early = batch[256:][use].clone()
            early[torch.arange(6)[None,:] >= lengths[use,None]] = 0
            loss += .35*F.cross_entropy(forward(net,early,qat)[0][:,1:], y[b][256:][use]-1)
        v, h = valid[b], large[b]
        if h.any():
            loss += .22*(1-F.cosine_similarity(net.hidden(z[h]),hidden[b][h]).mean())
        if v.any():
            loss -= .35*(phone[b][v]*net.phone(z[v]).log_softmax(1)).sum(1).mean()
        idx = torch.cat([a[torch.randint(len(a),(n,))] for a,n in zip(pairs,(64,32,32))])
        student = forward(net,x[sim[idx]],qat)[0]
        with torch.no_grad():
            teacher = forward(net,x[fp[idx]],False)[0]
        good = teacher.argmax(1) == y[fp[idx]]
        if good.any():
            loss += .5*F.kl_div((student[good]/2).log_softmax(1),
                                (teacher[good]/2).softmax(1), reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    layers = [mean, std]
    for layer in (net.project,net.combine,net.output):
        layers.extend([quant(layer.weight) if qat else layer.weight,layer.bias])
    return [a.detach().tolist() for a in layers]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    data, lengths, fp, sim, hashes = prepare(a.package)
    print("paired chunks", len(fp), "labels",torch.bincount(data[1][sim]+1).tolist(),flush=True)
    if a.dry_run:
        return
    for seed in (45,2346,3407):
        for mode in ("paired","qat"):
            weights = train(data,lengths,fp,sim,seed,mode)
            with (a.out/f"{mode}-{seed}.json").open("x") as f:
                json.dump(dict(weights=weights, seed=seed, mode=mode, inputs=hashes,
                               encoder=prev.DIGEST,teacher=tp.PIN),f,allow_nan=False)
            print(seed,mode,flush=True)


if __name__ == "__main__":
    main()
