"""Learn a causal acoustic other-syllable head for the pinned 64-channel student."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import iford_cascade as cascade, iford_voices as voices
from tools.codex_assets import npu_pair as pair, npu_ptq

STUDENT = "03697cc63293c5d7fcbb948b57b703e6b147033c0b3db442c3a5097c5762d88c"
WIDTH = 12


def examples(torch, bridge, runner, rows):
    samples, targets = [], []
    for row, _, pcm, label, _ in rows:
        replace = "_replace_" in row.get("name", "")
        if not replace and label not in (1, 2):
            continue
        x = bridge.features(pcm+bytes(16000))
        y = torch.from_numpy(npu_ptq.replay(runner, x))
        wo = y.argmax(-1)==4
        if replace:
            hard, _ = voices.contrast_masks(torch, y[None], torch.tensor([len(y)]), [0],
                                             allow_empty=True)
            if not hard.any():
                continue
            other = hard[0]
        else:
            other = torch.zeros_like(wo)
        for t in (wo | other).nonzero().flatten().tolist():
            if t+1 >= WIDTH:
                samples.append(torch.from_numpy(x[t+1-WIDTH:t+1].copy()).flatten())
                targets.append(int(other[t]))
    return torch.stack(samples), torch.tensor(targets)


def train(torch, x, labels):
    if not (labels==1).any() or not (labels==0).any() or not torch.isfinite(x).all():
        raise ValueError("need finite speech and substitution frames")
    # A linear temporal convolution, with both classes equally weighted.
    weights = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([weights, bias], max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        z = x @ weights + bias
        cost = torch.nn.functional.softplus((1-2*labels)*z)
        loss = cost[labels==1].mean()+cost[labels==0].mean()+.003*weights.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    scores = (x @ weights+bias).detach()
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite model")
    return weights.detach(), bias.detach(), scores


def prototypes(torch, x, labels, count=12):
    """Spherical k-means on substitution contexts, deterministic farthest seeds."""
    normalize = torch.nn.functional.normalize
    values = normalize(x[labels==1], dim=1)
    if len(values)<count:
        raise ValueError("insufficient training examples")
    centers = values[:1]
    for _ in range(1,count):
        nearest = (values @ centers.T).amax(1)
        centers = torch.cat((centers, values[nearest.argmin()][None]))
    for _ in range(20):
        assignment = (values @ centers.T).argmax(1)
        centers = normalize(torch.stack([values[assignment==i].mean(0)
                           if (assignment==i).any() else centers[i] for i in range(count)]), dim=1)
    return centers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and (not args.output or args.output.exists()):
        parser.error("need fresh output")
    import torch
    torch.set_num_threads(1)
    graph = cascade.student_graph(args.student)
    if pair.sha(graph)!=STUDENT:
        raise ValueError("unexpected student")
    groups, _ = pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    from tools.codex_assets import npu_r7_train as r7
    rows, _, _ = r7.enrich(groups, *r7.scenes.load(ROOT/"build"), "broad")
    rows.extend(voices.rows(groups, True))
    bridge = cascade.stress.evaluation.pair.Bridge(cascade.stress.vote.R7/"bridge.so")
    x, labels = examples(torch, bridge, npu_ptq.session(graph), rows)
    w, b, scores = train(torch, x, labels)
    centers = prototypes(torch, x, labels)
    print("frames", labels.bincount().tolist(), "quantiles",
          [scores[labels==i].quantile(torch.tensor([0.,.1,.5,.9,.99,1.])).tolist() for i in (0,1)])
    if args.dry_run:
        return
    args.output.mkdir(parents=True)
    doc = dict(student=STUDENT, width=WIDTH, weights=w.tolist(), bias=float(b), centers=centers.tolist(),
               frames=labels.bincount().tolist(), pcm=[pair.sha(r[2]) for r in rows],
               sources={p.name:pair.sha(p.read_bytes()) for p in
                        (Path(__file__),Path(voices.__file__),Path(cascade.__file__))})
    (args.output/"competition.json").write_text(json.dumps(doc, allow_nan=False, indent=2))
    numbers = ",".join(float(v).hex()+"f" for v in w)
    vectors = ",".join(float(v).hex()+"f" for v in centers.flatten())
    (args.output/"competition_weights.h").write_text(
        f"static const float competition_centers[] = {{{vectors}}};\n"
        f"static const float competition_weights[] = {{{numbers}}};\n"
        f"static const float competition_bias = {float(b).hex()}f;\n")


if __name__ == "__main__":
    main()
