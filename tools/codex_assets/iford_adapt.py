"""Train-only constrained adaptation of the R1 wo output filter. Research only."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import iford_verify, npu_pair, npu_ptq, npu_r9_distill as kd

WO = 2093
HAO = 1401
WO4 = "7e3b4adf0577b29a61d14d63f3d316cade29c4e7e4d1d24fb9a0076a3bf76d02"


def hao_target(scores, gap):
    """Pick at most one near miss between ni and xiao, never in padding."""
    best = scores.argmax(1)
    for start in (best == 1027).nonzero().flatten().tolist():
        stop = min(len(best), start+26)
        ends = (best[start+6:stop] == 1462).nonzero().flatten()
        if not ends.numel():
            continue
        end = start+6+int(ends[0])
        left, right = start+3, min(start+14,end-2)
        if right <= left or (best[start:end] == HAO).any():
            continue
        at = left+int(gap[left:right].argmax())
        if -8 < gap[at] < 0 and best[at] == 0:
            return at
    return None


def corrected_filter(torch, features, gaps, targets, bound):
    # Freeze all competitors. Limit the total logit shift, including on negatives.
    if not targets or not torch.isfinite(features).all() or not torch.isfinite(gaps).all():
        raise ValueError("need finite features and supported weak targets")
    scale = features.square().mean(0).sqrt().clamp_min(.1)
    x = features/scale
    delta = torch.zeros(x.size(1), requires_grad=True)
    opt = torch.optim.Adam([delta], lr=.008)
    mask = torch.ones_like(gaps, dtype=torch.bool)
    mask[targets] = False
    if not mask.any():
        raise ValueError("need anchor frames")
    losses = []
    for _ in range(80):
        opt.zero_grad()
        shift = x @ delta
        # Ask for a small positive margin, with stronger protection on near ties.
        hinge = (1.5-gaps[targets]-shift[targets]).relu().square().mean()
        drift = (shift.square()*(1+8*(gaps.abs()<3)))[mask].mean()
        loss = hinge + drift + delta.square().sum()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        change = x @ delta
        factor = min(1., bound/max(.0001, float(change.abs().max())))
        return (delta/scale)*factor, (losses[0], losses[-1]), float(change.abs().max())*factor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "lib", "graph"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--bound", type=int, choices=(2, 4, 6), default=4)
    p.add_argument("--hao", action="store_true", help="Start from the pinned wo4 graph and adapt hao")
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.dry_run and not args.output:
        p.error("provide fresh output directory")
    import torch
    import onnx
    from onnx import helper as h, numpy_helper as nh
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    w = iford_verify.Window(args.package, args.lib)
    groups, _ = npu_pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    rows = list(groups["train"])
    base, token = (WO4, HAO) if args.hao else (kd.R1, WO)
    raw = npu_pair.bound(args.graph, base)
    if args.hao:
        from tools.codex_assets import iford_voices
        voices = iford_voices.rows(groups)
        rows.extend(voices)
        additions = [(r[0]["name"],r[3],r[0]["pcm_sha256"]) for r in voices]
    else:
        additions = kd.repeat_views(torch, groups, rows, args.package, args.lib, args.graph, weak_xiao=True)
    model = onnx.load_from_string(raw)
    layer = model.graph.node[-1]
    if layer.name != "logits":
        raise ValueError("unexpected head")
    model.graph.output.append(h.make_tensor_value_info(layer.input[0], onnx.TensorProto.FLOAT, [1,140,1,80]))
    runner = npu_ptq.session(model.SerializeToString())
    hidden, margins, targets = [], [], []
    offset = 0
    for row, _, pcm, label, _ in rows:
        audio = pcm+bytes(16000)
        start = max(0, len(audio)-77280)
        v, n = w.features(audio[start:])
        logits, x = runner.run(None, {"features": v.transpose(0,3,1,2)})
        scores = torch.from_numpy(logits[0,:,0,:n].T)
        gap = scores[:,token]-torch.cat([scores[:,:token],scores[:,token+1:]],1).amax(1)
        hidden.append(torch.from_numpy(x[0,:,0,:n].T.copy()))
        margins.append(gap)
        path = row.get("repeat_path")
        if args.hao and label == 1:
            at = hao_target(scores, gap)
            if at is not None:
                targets.append(offset+at)
        if path and label == 2 and path[1][2] >= .8:
            # Only the interior wo, surrounded by independently supported xiao onsets.
            centers = [round((frame+16-start/640)/1.5) for _,frame,_ in path]
            a,b,c = centers[:3]
            if 0 <= a < b < c < n and min(b-a,c-b) >= 3:
                if all(1462 in scores[max(0,k-2):k+3].argmax(1) for k in (a,c)):
                    at = b-2+int(gap[b-2:b+3].argmax())
                    if -9 < gap[at] < 1.5:
                        targets.append(offset+at)
        offset += n
    print("train views", len(rows), "weak targets", token, len(targets), flush=True)
    if args.dry_run:
        return
    update, losses, peak = corrected_filter(torch, torch.cat(hidden), torch.cat(margins), targets, args.bound)
    del model.graph.output[-1]
    param = next(t for t in model.graph.initializer if t.name==layer.input[1])
    weights = nh.to_array(param).copy()
    weights[token,:,0,0] += update.numpy()
    param.CopyFrom(nh.from_array(weights, param.name))
    onnx.checker.check_model(model, full_check=True)
    graph = model.SerializeToString()
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output/"adapt.onnx").write_bytes(graph)
    report = dict(base=base, catalog=npu_pair.CATALOG, split="train", views=len(rows),
                  additions=additions, targets=len(targets), frames=offset, losses=losses,
                  bound=args.bound, peak_train_shift=peak, graph=npu_pair.sha(graph), token=token,
                  source=npu_pair.sha(Path(__file__).read_bytes()), qualified=False)
    (args.output/"train.json").write_text(json.dumps(report,allow_nan=False,indent=2))
    print(losses, peak)


if __name__ == "__main__":
    main()
