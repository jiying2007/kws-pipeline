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
    parser.add_argument("--distill", choices=("mean", "aligned", "prefix", "fsmn"), help="R9 single graph student")
    parser.add_argument("--fsmn-package", type=Path)
    parser.add_argument("--fsmn-lib", type=Path)
    parser.add_argument("--fsmn-graph", type=Path)
    parser.add_argument("--wide-base", type=Path, help="Pinned 128-channel CTC base directory for FSMN distillation")
    parser.add_argument("--hard-negatives", action="store_true", help="Mine weak prefix links in training negatives")
    parser.add_argument("--repeat-base", type=Path, help="Adapt the pinned 64-channel FSMN student for repeated xiao-wo")
    parser.add_argument("--weak-xiao", action="store_true", help="Weaken second xiao and re-align augmented syllables")
    parser.add_argument("--repeat-blocks", type=int, choices=(1, 2, 4), help="Fine-tune the final causal blocks with CTC and distillation")
    parser.add_argument("--voice-depth", type=int, choices=(2, 4, 7), help="Train on separate Mandarin voices, with frozen student anchors")
    parser.add_argument("--voice-base96", type=Path, help="Adapt pinned 96-channel base using a frozen 64-channel mentor")
    parser.add_argument("--substitutions", action="store_true", help="Include train-only xiao-X-xiao-wo negatives")
    parser.add_argument("--hidden-kd", action="store_true", help="Transfer FSMN hidden frame relations")
    parser.add_argument("--wo-contrast", type=float, choices=(.25,.5,1.), help="Fold a train-only competing projection into wo")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.wo_contrast:
        if not args.repeat_base or args.weak_xiao or args.repeat_blocks or args.voice_depth or args.hidden_kd or args.voice_base96:
            parser.error("--wo-contrast requires --repeat-base without other adaptation modes")
        args.substitutions = True
    if (args.substitutions or args.hidden_kd) and not (args.voice_depth or args.wo_contrast):
        parser.error("voice augmentation and hidden distillation require --voice-depth")
    if args.voice_base96 and not args.voice_depth:
        parser.error("--voice-base96 requires --voice-depth")
    if args.voice_depth and (not args.repeat_base or args.weak_xiao or args.repeat_blocks):
        parser.error("--voice-depth requires --repeat-base without repeat adaptation flags")
    if args.repeat_blocks and not args.weak_xiao:
        parser.error("--repeat-blocks requires --weak-xiao")
    if args.weak_xiao and not args.repeat_base:
        parser.error("--weak-xiao requires --repeat-base")
    if args.repeat_base and (args.distill != "fsmn" or args.wide_base or args.hard_negatives):
        parser.error("--repeat-base requires --distill fsmn without wide or prefix-negative adaptation")
    if args.hard_negatives and args.distill != "fsmn":
        parser.error("--hard-negatives requires --distill fsmn")
    if args.wide_base is not None and args.distill != "fsmn":
        parser.error("--wide-base requires --distill fsmn")
    if args.wide_base is not None:
        from tools.codex_assets.npu_r9_distill import WIDE_BASE
        pair.bound(args.wide_base/"ctc.pt", WIDE_BASE)
    inputs = args.fsmn_package, args.fsmn_lib, args.fsmn_graph
    if (args.distill == "fsmn" and not all(inputs)) or (args.distill != "fsmn" and any(inputs)):
        parser.error("use --fsmn-package, --fsmn-lib and --fsmn-graph together with --distill fsmn")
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
    scene_count = len(extra)
    if args.repeat_base:
        import torch
        from tools.codex_assets import npu_r9_distill
        pair.bound(args.repeat_base/"ctc.pt", npu_r9_distill.REPEAT_BASE)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        if args.voice_depth or args.wo_contrast:
            from tools.codex_assets import iford_voices
            if args.voice_base96:
                pair.bound(args.voice_base96/"ctc.pt", iford_voices.BASE96)
            if args.hidden_kd:
                pair.bound(args.fsmn_graph, iford_voices.HAO4)
            voices = iford_voices.rows(groups, args.substitutions)
            rows.extend(voices)
            extra.extend((v[0]["name"], v[3], v[0]["pcm_sha256"]) for v in voices)
        else:
            extra.extend(npu_r9_distill.repeat_views(torch, groups, rows, *inputs, weak_xiao=args.weak_xiao))
    print("train", len(rows), "scene additions", scene_count,
          "voice additions" if args.voice_depth or args.wo_contrast else "repeat additions", len(extra)-scene_count, flush=True)
    if args.dry_run:
        return
    import torch
    from research.direct_fit.runner import paired_models
    from research.direct_kws.model import DirectKWSSpec
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    channels = 96 if args.voice_base96 else (128 if args.wide_base else 64)
    spec = DirectKWSSpec(channels, (3,)*7, (1, 2, 4, 8, 16, 32, 64))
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
        peaks = None
        if args.wo_contrast:
            losses, params = iford_voices.fit_competitor(torch, Chunked(model), batch, rows,
                                                          args.repeat_base, args.adapt, args.wo_contrast)
            recipe["substitutions"] = 96
        elif args.voice_depth:
            mentor = None
            if args.voice_base96:
                small = DirectKWSSpec(64, (3,)*7, (1, 2, 4, 8, 16, 32, 64))
                mentor = Chunked(paired_models(small, args.seed, torch)["ctc"])
            hidden = None
            if args.hidden_kd:
                hidden = iford_voices.hidden_frames(torch, rows, batch[1], *inputs)
                recipe["frontend_lib"] = pair.sha(args.fsmn_lib.read_bytes())
            if args.substitutions:
                recipe["substitutions"] = 96
            losses, params = iford_voices.fit(torch, Chunked(model), batch, args.repeat_base,
                                              args.adapt, len(voices), args.voice_depth,
                                              wide=args.voice_base96, mentor=mentor, hidden=hidden)
        if args.voice_depth or args.wo_contrast:
            params["voice_source"] = pair.sha(Path(iford_voices.__file__).read_bytes())
            params["synthesis_source"] = pair.sha(Path(iford_voices.iford_cascade.__file__).read_bytes())
        elif args.repeat_base:
            losses, params = npu_r9_distill.fit_repeat(torch, Chunked(model), batch, rows,
                                                       args.repeat_base, args.adapt, *inputs, realign=args.weak_xiao,
                                                       blocks=args.repeat_blocks or 0)
        else:
            if args.distill == "fsmn":
                peaks = npu_r9_distill.fsmn_peaks(torch, rows, *inputs)
            losses, params = npu_r9_distill.fit(torch, Chunked(model), batch, args.distill, args.adapt,
                                                peaks, wide_base=args.wide_base, hard_negatives=args.hard_negatives)
        if args.distill == "fsmn" and not (args.voice_depth or args.wo_contrast):
            recipe.update(fsmn_graph=npu_r9_distill.R1, frontend_lib=pair.sha(args.fsmn_lib.read_bytes()))
        if args.wide_base:
            recipe["channels"] = channels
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
