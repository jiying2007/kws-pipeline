"""Train a scene-enriched CTC arm with the R4 architecture and train-only hints."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import npu_ctc_r3 as r3, npu_pair as pair, npu_tcn
from tools.codex_assets import pcr02_r1_scenes as scenes

PROFILES = {
    "media": ("rear_playback", "mid_media_v2", "far_motor"),
    "broad": ("rear_playback", "mid_media_v2", "far_motor", "mid_fan_v2", "near_clean"),
}
TEACHER = "30244c84d976f00f51d9525c9cadeb29e6df67ca0d982c2035501ae1820aea62"


def adapt(torch, model, batch, clean_count, steps, seed, targets=None):
    import torch.nn.functional as F
    import io
    raw = pair.bound(ROOT/"build/npu-r4-noise-1212/ctc.pt", TEACHER)
    model.core.load_state_dict(torch.load(io.BytesIO(raw), weights_only=True,
                                          map_location="cpu")["state_dict"])
    torch.manual_seed(seed)
    x, lengths, _, tokens, sizes = batch
    valid = torch.arange(x.size(1))[:, None] < lengths[None, :clean_count]
    # Preserve the original decision surface even on weak non-blank frames.
    model.eval()
    with torch.no_grad():
        teacher = model(x[:clean_count])[valid].detach()
        if targets is not None:
            aligned = torch.arange(x.size(1))[:, None] < lengths[targets][None, :]
            reference = model(x[:clean_count])[:, targets][aligned]
    opt = torch.optim.AdamW(model.parameters(), lr=0.00015)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        ctc = F.ctc_loss(logits.log_softmax(-1), tokens, lengths, sizes)
        preserve = F.mse_loss(logits[:, :clean_count][valid], teacher)
        loss = ctc + 0.1 * preserve
        if targets is not None:
            # Match only source-duration frames. Keep the scene tail in CTC.
            paired = F.mse_loss(logits[:, clean_count:][aligned], reference)
            loss = ctc + 0.5 * preserve + 0.2 * paired
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    return losses


def enrich(groups, clean, matrix, profile):
    rows = list(groups["train"])
    refs = rows.copy()
    extra = []
    held = {row["file_sha256"] for split, batch in groups.items() if split != "train"
            for row, *_ in batch}
    seen = set()
    for source in refs:
        row, path, pcm, label, tokens = source
        key = row["file_sha256"]
        if key not in clean:
            continue
        if key in seen or key in held or clean[key] != (label, pcm):
            raise ValueError("scene source split or PCM mismatch")
        seen.add(key)
        for name in PROFILES[profile]:
            audio = matrix[name][key]
            if len(audio) < len(pcm) or len(audio) % 2:
                raise ValueError("invalid scene length")
            extra.append((name, key, pair.sha(audio)))
            rows.append((row, path, audio, label, tokens))
    if len(seen) != 12 or set(clean)-seen != (set(clean) & held) or len(clean) != 20:
        raise ValueError("unexpected R6 scene allocation")
    lookup = {r[0]["file_sha256"]: r for r in refs}
    return rows, refs + [lookup[key] for _, key, _ in extra], extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--seed", type=int, default=1212)
    parser.add_argument("--adapt", type=int, choices=(8, 24, 48))
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--joint", choices=("head", "tail"), help="R8 train-only negative joins")
    parser.add_argument("--distill", choices=("mean", "aligned", "prefix"), help="R9 single graph student")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.distill and (not args.adapt or args.joint or args.paired):
        parser.error("--distill requires --adapt without --joint or --paired")
    if args.paired and not args.adapt:
        parser.error("--paired requires --adapt")
    if args.joint and (not args.adapt or args.paired):
        parser.error("--joint requires --adapt without --paired")
    if not args.output and not args.dry_run:
        parser.error("--output required")
    groups, audit = pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    rows, refs, extra = enrich(groups, *scenes.load(ROOT/"build"), args.profile)
    if args.joint or args.distill:
        from tools.codex_assets import npu_r8_joint
        provenance = npu_r8_joint.extend(rows, groups, pair.sha)
    print("train", len(rows), "scene additions", len(extra), flush=True)
    if args.dry_run:
        return
    import torch
    from research.direct_fit.runner import paired_models
    from research.direct_kws.model import DirectKWSSpec
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    spec = DirectKWSSpec(64, (3,)*7, (1, 2, 4, 8, 16, 32, 64))
    batch = pair.acoustic(torch, rows)
    model = paired_models(spec, args.seed, torch)["ctc"]
    class Chunked(torch.nn.Module):
        def __init__(self, core):
            super().__init__()
            self.core = core

        @property
        def in_proj(self):
            return self.core.in_proj

        def forward(self, x):
            # Each independent stream has its own history. Join time-major logits.
            return torch.cat([self.core(part) for part in x.split(30)], dim=1)

    recipe = dict(profile=args.profile, seed=args.seed, steps=args.adapt or 150, width=1,
                  additions=extra)
    if args.distill:
        from tools.codex_assets import npu_r9_distill
        losses, params = npu_r9_distill.fit(torch, Chunked(model), batch, args.distill, args.adapt)
        recipe.update(params, joins=provenance,
                      joint_source=pair.sha(Path(npu_r8_joint.__file__).read_bytes()),
                      distill_source=pair.sha(Path(npu_r9_distill.__file__).read_bytes()))
    elif args.joint:
        checkpoint = pair.bound(ROOT/"build/npu-r4-noise-1212/ctc.pt", TEACHER)
        losses, params = npu_r8_joint.fit(torch, Chunked(model), batch, checkpoint,
                                           args.joint, args.adapt)
        recipe.update(params, teacher=TEACHER, joint=args.joint, joins=provenance,
                      joint_source=pair.sha(Path(npu_r8_joint.__file__).read_bytes()))
    elif args.adapt:
        targets = None
        if args.paired:
            by_key = {r[0]["file_sha256"]: i for i, r in enumerate(groups["train"])}
            targets = torch.tensor([by_key[key] for _, key, _ in extra])
        losses = adapt(torch, Chunked(model), batch, len(groups["train"]), args.adapt, args.seed,
                       targets)
        recipe.update(teacher=TEACHER, lr=0.00015, preserve=0.1)
        if args.paired:
            recipe.update(preserve=0.5, paired=0.2)
    else:
        hints = r3.weak_centres(torch, refs, batch[0].size(1))
        views = r3.noise_views(torch, rows, args.seed)
        _, losses = r3.train(torch, Chunked(model), batch, args.seed, 150, 1, True, hints, views)
        recipe.update(hints="clean-source", augment=True, noise="r4")
    scope = "observed-synthetic-weak-label-v1"
    checkpoint = args.output/"ctc.pt"
    torch.save(dict(state_dict=model.state_dict(), recipe=recipe, spec=spec.to_dict(),
                    product_export_compatible=False, catalog_sha256=pair.CATALOG), checkpoint)
    with torch.no_grad():
        graph = npu_tcn.export_graph(torch, model, 2)
        metrics, streams = {}, []
        for split, originals in groups.items():
            x, lengths, labels, _, _ = pair.acoustic(torch, originals)
            logits = model(x)
            metrics[split] = pair.scores_for("ctc", [logits[:n, i] for i, n in enumerate(lengths)], labels)
            streams.extend(x[i:i+1, :n] for i, n in enumerate(lengths))
        parity = npu_tcn.compare(torch, model, graph, 2, streams)
    record = dict(graph_sha256=pair.sha(graph), checkpoint_sha256=pair.sha(checkpoint.read_bytes()),
                  loss=[losses[0], losses[-1]], parity=parity, confusion=metrics)
    report = dict(scope=scope, catalog_sha256=pair.CATALOG, recipe=recipe,
                  audit=audit["identity_disjointness"], spec=spec.to_dict(), arms={"ctc": record},
                  sources={Path(m.__file__).name: pair.sha(Path(m.__file__).read_bytes())
                           for m in (r3, pair, npu_tcn, scenes, sys.modules[__name__])},
                  torch=str(torch.__version__), product_qualified=False, ipu_tested=False)
    (args.output/"ctc.onnx").write_bytes(graph)
    (args.output/"pair.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(record["loss"])


if __name__ == "__main__":
    main()
