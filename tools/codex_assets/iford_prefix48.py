"""Train causal word heads with prefix-only contrast and two aligned teachers."""
import argparse
import json
from pathlib import Path

from tools.codex_assets import iford_temporal45 as tp
from tools.codex_assets.iford_teacher46 import DIGEST

torch, F = tp.torch, tp.F


def load_views(root):
    parts, hashes = [], {}
    for name in ("large", "weak", "s02"):
        path = root / (name + ".pt")
        hashes[name] = tp.sha256(path.read_bytes()).hexdigest()
        meta = json.loads((root / (name + "-45.json")).read_text())
        expected = ("73fbb729ec9f5a506c70e038896b21c67574b65e34f04f9c4820e9c974975634"
                    if name == "weak" else meta["provenance"]["data"])
        if (hashes[name] != expected or meta["teacher"] != tp.PIN
                or (name == "large" and meta["provenance"]["encoder"] != DIGEST)):
            raise ValueError("training data changed: " + name)
        x, y, h, p, valid = torch.load(path, map_location="cpu", weights_only=True)
        if (x.shape != (len(y), 6, 136) or h.shape != (len(y), 320)
                or p.shape != (len(y), 6) or valid.shape != y.shape
                or not torch.allclose(p[valid].sum(1), torch.ones_like(p[valid, 0]), atol=1e-4)):
            raise ValueError("invalid aligned teacher")
        # Phone coordinates agree across views. Hidden vectors do not.
        parts.append((x, y, h, p, valid, valid & (name == "large")))
    return tuple(torch.cat(a) for a in zip(*parts)), hashes


def train(data, seed, prefix, *, prefix_lengths=None):
    torch.manual_seed(seed)
    x, y, hidden, phone, valid, large = data
    mean, std = x[:, -1].mean(0), x[:, -1].std(0).clamp_min(.06)
    x = ((x - mean) / std).clamp(-6, 6)
    hidden = hidden - hidden[large].mean(0)
    ids = [torch.where(y == k)[0] for k in range(3)]
    net = tp.Temporal()
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 500)
    for _ in range(500):
        b = torch.cat([a[torch.randint(len(a), (n,))] for a, n in zip(ids, (256, 48, 48))])
        batch = x[b] + .055 * torch.randn_like(x[b])
        logits, z, p = net(batch)
        ce = F.cross_entropy(logits, y[b], reduction="none")
        loss = ce.mean() + .35 * ce[:256].topk(32).values.mean()
        loss += .45 * F.cross_entropy(logits[256:, 1:], y[b][256:] - 1)
        if prefix and prefix_lengths is not None:
            lengths = prefix_lengths[b[256:]]
            use = lengths > 0
            if use.any():
                early = batch[256:][use].clone()
                early[torch.arange(6)[None, :] >= lengths[use, None]] = 0
                loss += .35 * F.cross_entropy(net(early)[0][:, 1:], y[b[256:]][use] - 1)
        elif prefix:
            # Hide the last 300 or 600 ms only in the auxiliary two-word loss.
            # Never label a partial prefix as a complete wake.
            early = batch[256:].clone()
            early[:, -1] = 0
            early[::2, -2] = 0
            first = net(early)[0][:, 1:]
            loss += .35 * F.cross_entropy(first, y[b][256:] - 1)
        v, h = valid[b], large[b]
        if h.any():
            loss += .22 * (1 - F.cosine_similarity(z[h], hidden[b][h]).mean())
        if v.any():
            loss -= .35 * (phone[b][v] * p[v].log_softmax(1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    layers = [mean, std, *net.project.parameters(), *net.combine.parameters(), *net.output.parameters()]
    return [a.detach().tolist() for a in layers]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, hashes = load_views(tp.inc.ROOT / "build/iford-gate46")
    print("rows, phone, large", len(data[1]), int(data[4].sum()), int(data[5].sum()), flush=True)
    if args.dry_run:
        return
    for seed in (45, 2346, 3407):
        for prefix in (True, False):
            weights = train(data, seed, prefix)
            path = args.root / (("prefix" if prefix else "control") + f"-{seed}.json")
            with path.open("x") as f:
                json.dump(dict(weights=weights, seed=seed, prefix=prefix, teacher=tp.PIN,
                               encoder=DIGEST, inputs=hashes), f, allow_nan=False)
            print(path.name, flush=True)


if __name__ == "__main__":
    main()
