"""Training-only CTC temporal aggregation, fixed R2 streaming ABI and decoder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def temporal_mean(logits, lengths, width):
    """Average only valid timesteps, including the last incomplete group."""
    import torch
    import torch.nn.functional as F
    if width not in (1, 2, 4, 8) or lengths.shape != (logits.size(1),):
        raise ValueError("invalid CTC grouping")
    if (lengths <= 0).any() or (lengths > len(logits)).any():
        raise ValueError("invalid lengths")
    mask = torch.arange(len(logits))[:, None] < lengths
    padded = (-len(logits)) % width
    total = F.pad(logits.masked_fill(~mask[..., None], 0), (0, 0, 0, 0, 0, padded))
    counts = F.pad(mask, (0, 0, 0, padded)).reshape(-1, width, len(lengths)).sum(1)
    reduced = total.reshape(-1, width, *logits.shape[1:]).sum(1)
    return reduced / counts.clamp_min(1)[..., None], (lengths+width-1)//width


def weak_centres(torch, rows, length):
    """Sparse relative-time hints from training PCM only. -100 means unlabelled."""
    import torch.nn.functional as F
    targets = torch.full((length, len(rows)), -100, dtype=torch.long)
    for i, (_, _, pcm, _, tokens) in enumerate(rows):
        wave = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
        frames = 1 + (len(wave)-400+319)//320
        energy = F.pad(wave, (0, 400+(frames-1)*320-len(wave))).unfold(0,400,320).square().mean(1)
        if frames > length or not tokens or energy.max() <= 0:
            raise ValueError("invalid hint source")
        voiced = torch.where(energy >= energy.max()*.001)[0]
        for j, token in enumerate(tokens):
            index = int(voiced[int((j+.5)*len(voiced)/len(tokens))])
            if len(voiced) < len(tokens)*3:
                raise ValueError("insufficient active frames for hints")
            targets[max(0,index-1):min(frames,index+2),i] = token
    return targets


def noise_views(torch, rows, seed):
    """Same train PCM and timings, alternating white and smoothed noise."""
    from tools.codex_assets.npu_pair import acoustic
    views = []
    rng = torch.Generator().manual_seed(seed + 4031)
    for level, smooth in ((15, False), (25, True), (25, False), (15, True)):
        noisy = []
        for row, path, pcm, label, tokens in rows:
            x = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
            n = torch.randn(x.shape, generator=rng)
            if smooth:
                n = torch.nn.functional.avg_pool1d(n[None,None], 7, 1, 3)[0,0]
            y = x + n * (x.norm() / (10**(level/20) * n.norm()))
            raw = y.round().clamp(-32768, 32767).to(torch.int16).numpy().tobytes()
            noisy.append((row, path, raw, label, tokens))
        views.append(acoustic(torch, noisy)[0])
    return views


def train(torch, model, batch, seed, steps, width, augment, hints=None, views=()):
    import torch.nn.functional as F
    from tools.codex_assets.npu_pair import LABELS
    torch.manual_seed(seed)
    x, lengths, _, tokens, sizes = batch
    valid = torch.arange(x.size(1))[None, :] < lengths[:, None]
    std, mean = torch.std_mean(x[valid], dim=0)
    scale = std.clamp_min(.01)
    x = (x-mean)/scale
    if any(v.shape != x.shape or not torch.isfinite(v).all() for v in views):
        raise ValueError("invalid noise view")
    pool = torch.stack([x] + [(v-mean)/scale for v in views])
    noise_rng = torch.Generator().manual_seed(seed + 4321)
    candidates = [v[1] for v in LABELS.values()]
    indices = torch.tensor([candidates.index(t.tolist()) for t in tokens.split(sizes.tolist())])
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        features = x
        if views:
            ids = torch.randint(0, len(views)*2, (len(x),), generator=noise_rng)
            features = pool[(ids-len(views)+1).clamp_min(0), torch.arange(len(x))]
        if augment:
            # Frequency shifts interpolate adjacent logmel bins. Keep all frames.
            offset = torch.empty(len(x), 1, 1).uniform_(-.85, .85)
            left = torch.cat([features[..., :1], features[..., :-1]], -1)
            right = torch.cat([features[..., 1:], features[..., -1:]], -1)
            features = torch.lerp(features, torch.where(offset < 0, left, right), offset.abs())
            features = features + torch.randn_like(features)*.04
        hidden = F.dropout1d(features.transpose(1, 2), p=.12).transpose(1, 2)
        pred, n = temporal_mean(forward_streams(torch, model, hidden), lengths, width)
        logp = pred.log_softmax(-1)
        if n.min() < max(map(len, candidates)):
            raise ValueError("candidate alignment too short")
        costs = [F.ctc_loss(logp, torch.tensor(t).repeat(len(x), 1), n,
                            torch.full_like(n, len(t)), reduction="none") for t in candidates]
        loss = F.ctc_loss(logp, tokens, n, sizes) + .5 * F.cross_entropy(-torch.stack(costs, 1), indices)
        if hints is not None and step < steps*.75:
            if width != 1:
                raise ValueError("hints use the native time axis")
            loss = loss + 2 * (1-step/(steps*.75)) * F.cross_entropy(
                pred.reshape(-1, 5), hints.flatten())
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        model.in_proj.weight.div_(scale)
        model.in_proj.bias.sub_(model.in_proj.weight @ mean)
    return model.eval(), losses


def forward_streams(torch, model, x):
    # Preserve one loss and optimizer update across all independent streams.
    if model.in_proj.out_features <= 128:
        return model(x)
    from torch.utils.checkpoint import checkpoint
    return torch.cat([checkpoint(model, part, use_reentrant=False)
                      if torch.is_grad_enabled() else model(part)
                      for part in x.split(15)], dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--width", type=int, choices=(1, 2, 4, 8), default=4)
    p.add_argument("--channels", type=int, choices=(64, 96, 128, 192), default=64,
                   help="Host-only capacity experiment. The board ABI requires 64.")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--train-noise", action="store_true", help="R4 train-only 15/25 dB waveform mixing")
    p.add_argument("--hints", action="store_true", help="sparse training-only weak timing prior")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    if not 1 <= args.steps <= 500 or not (args.output or args.dry_run):
        p.error("need 1..500 steps and --output or --dry-run")
    sys.path[:0] = [str(ROOT), str(ROOT / "training")]
    import torch
    from tools.codex_assets import npu_pair as pair, npu_tcn
    from research.direct_fit.runner import paired_models
    from research.direct_kws.model import DirectKWSSpec
    groups, audit = pair.corpus(args.data)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    spec = DirectKWSSpec(args.channels, (3,)*7, (1, 2, 4, 8, 16, 32, 64))
    train_batch = pair.acoustic(torch, groups["train"])
    if args.hints and args.width != 1:
        p.error("--hints requires --width 1")
    hints = weak_centres(torch, groups["train"], train_batch[0].size(1)) if args.hints else None
    views = noise_views(torch, groups["train"], args.seed) if args.train_noise else ()
    if args.dry_run:
        print("train samples", len(train_batch[0]), "shortest grouped sequence",
              int((train_batch[1].min()+args.width-1)//args.width))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    model = paired_models(spec, args.seed, torch)["ctc"]
    model, losses = train(torch, model, train_batch, args.seed, args.steps, args.width, args.augment, hints, views)
    identities = [{key: row[key] for key in ("file_sha256", "pcm_sha256", "frames", "source_id")}
                  for row, *_ in groups["train"]]
    scope = "observed-synthetic-weak-label-v1"
    sources = {name: pair.sha((ROOT/name).read_bytes()) for name in (
        "tools/codex_assets/npu_ctc_r3.py", "tools/codex_assets/npu_pair.py",
        "tools/codex_assets/npu_tcn.py", "research/direct_fit/runner.py",
        "research/direct_kws/model.py", "research/candidate_encoders/torch_models.py",
        "training/frontend.py", "training/frontend_spec.py", "training/audit_dataset.py")}
    recipe = dict(seed=args.seed, width=args.width, augment=args.augment, steps=args.steps, hints=args.hints)
    if args.channels != 64:
        recipe["channels"] = args.channels
    if args.train_noise:
        recipe["noise"] = "pcm-white-smoothed-15-25db-half-v1"
    ckpt = args.output / "ctc.pt"
    torch.save(dict(training=identities, state_dict=model.state_dict(), spec=spec.to_dict(),
                    scope=scope, product_export_compatible=False, arm="ctc", recipe=recipe,
                    sources=sources, catalog_sha256=pair.CATALOG), ckpt)
    restored = paired_models(spec, args.seed, torch)["ctc"].eval()
    restored.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu")["state_dict"])
    with torch.no_grad():
        graph = npu_tcn.export_graph(torch, restored, 2)
        metrics, streams = {}, []
        for key, rows in groups.items():
            x, lengths, labels, _, _ = pair.acoustic(torch, rows)
            logits = forward_streams(torch, model, x)
            metrics[key] = pair.scores_for("ctc", [logits[:n, i] for i,n in enumerate(lengths)], labels)
            streams.extend(x[i:i+1, :n] for i,n in enumerate(lengths))
        parity = npu_tcn.compare(torch, model, graph, 2, streams)
    (args.output / "ctc.onnx").write_bytes(graph)
    record = dict(graph_sha256=pair.sha(graph), checkpoint_sha256=pair.sha(ckpt.read_bytes()),
                  loss=[losses[0], losses[-1]], confusion=metrics, parity=parity)
    report = dict(scope=scope, catalog_sha256=pair.CATALOG, torch=str(torch.__version__),
                  recipe=recipe, spec=spec.to_dict(), product_qualified=False, ipu_tested=False,
                  audit=audit["identity_disjointness"], sources=sources, arms={"ctc": record})
    (args.output / "pair.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(recipe, record["loss"], metrics)


if __name__ == "__main__":
    main()
