"""Pinned, observed synthetic weak-label experiment. Never a direct_fit checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unicodedata
import wave

ROOT = Path(__file__).resolve().parents[2]
CATALOG = "4074de3086a7b31367dcc2de965d5541c2417cdaf116366d25cd6d726364e4d8"
LABELS = {"你好小窝": (1, [1, 2, 3, 4]), "小窝小窝": (2, [3, 4, 3, 4]),
          "你好你好": (0, [1, 2, 1, 2]), "窝小窝": (0, [4, 3, 4])}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def bound(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError("content mismatch: " + path.name)
    return raw


def corpus(root):
    from training.audit_dataset import audit_splits
    groups = defaultdict(list)
    for item in json.loads(bound(root / "catalog.json", CATALOG))["datasets"]:
        folder = root / item["path"]
        manifest = json.loads(bound(folder / "manifest.json", item["manifest_sha256"]))
        splits = json.loads(bound(folder / "splits.json", item["splits_sha256"]))
        roles = {r["source_id"]: r["split"] for r in splits["recordings"]}
        lines = bound(folder / item["review_file"], item["review_sha256"])
        reviews = {(r["source_id"], r["file_sha256"]): r
                   for r in map(json.loads, lines.splitlines())}
        for row in manifest["recordings"]:
            review = reviews[row["source_id"], row["file_sha256"]]
            if review["verdict"] != "accepted" or any(
                    review[k] != row[k] for k in ("intended_text", "keyword_id", "kind")):
                raise ValueError("review mismatch")
            text = review["intended_text"]
            if item["review_type"] == "asr":
                actual = "".join(c for c in unicodedata.normalize("NFKC", review["asr_text"])
                                 if not c.isspace() and not unicodedata.category(c).startswith("P"))
                if actual != text:
                    raise ValueError("ASR disagreement")
            label, tokens = LABELS[text]
            if label != (row["keyword_id"] or 0):
                raise ValueError("invalid class")
            path = (folder / row["path"]).resolve(strict=True)
            if root.resolve() not in path.parents:
                raise ValueError("external audio")
            with wave.open(io.BytesIO(bound(path, row["file_sha256"])), "rb") as src:
                if src.getparams()[:4] != (1, 2, 16000, row["frames"]):
                    raise ValueError("invalid WAV")
                pcm = src.readframes(row["frames"])
            if len(pcm) != 2 * row["frames"] or sha(pcm) != row["pcm_sha256"]:
                raise ValueError("invalid PCM")
            groups[roles[row["source_id"]]].append((row, path, pcm, label, tokens))
    if set(groups) != {"train", "development_a", "development_b"} or len(groups["train"]) != 30:
        raise ValueError("unexpected split")
    with tempfile.TemporaryDirectory() as tmp:
        specs = []
        for key, rows in groups.items():
            path = Path(tmp) / (key + ".jsonl")
            with path.open("x") as f:
                for row, audio, *_ in rows:
                    f.write(json.dumps(dict(audio=str(audio), speaker_id=row["speaker_id"],
                                            source_id=row["source_id"])) + "\n")
            specs.append((key, path))
        audit = audit_splits(specs, fail_within_split=True,
                             require_metadata=("speaker_id", "source_id"))
    if not audit["clean"]:
        raise ValueError("split audit failed: " + str(audit["identity_violations"][:1]))
    return groups, audit


def acoustic(torch, rows):
    from frontend import features
    xs = []
    for _, _, pcm, _, _ in rows:
        x = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32768
        # Complete the last analysis window using right silence, never crop.
        n = 1 + (len(x) - 400 + 319) // 320
        if not 1 <= n <= 255:
            raise ValueError("out of context")
        xs.append(features(torch.nn.functional.pad(x, (0, 400 + (n-1)*320 - len(x)))))
    return (torch.nn.utils.rnn.pad_sequence(xs, batch_first=True),
            torch.tensor([len(x) for x in xs]), torch.tensor([r[3] for r in rows]),
            torch.tensor([t for r in rows for t in r[4]]),
            torch.tensor([len(r[4]) for r in rows]))


def background_stream(torch, training_rows):
    from frontend import features
    clips = [pcm for _, _, pcm, label, _ in training_rows if label == 0]
    if len(clips) < 2:
        raise ValueError("need multiple train negatives")
    pcm = bytes(32000).join(clips)
    return features(torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()/32768)[None]


def fit(torch, model, arm, batch, steps, recipe, background=None, terminal_span=1):
    import torch.nn.functional as F
    x, lengths, labels, tokens, sizes = batch
    if terminal_span != 1 and (arm != "direct" or int(lengths.min()) < terminal_span):
        raise ValueError("invalid terminal span")
    if background is not None and (arm != "direct" or recipe != "contrast"):
        raise ValueError("continuous background is a Direct contrast option")
    if recipe == "contrast":
        valid = torch.arange(x.size(1))[None, :] < lengths[:, None]
        std, mean = torch.std_mean(x[valid], dim=0)
        scale = std.clamp_min(.01)
        x = (x - mean) / scale
        if background is not None:
            background = (background - mean) / scale
        candidates = [v[1] for v in LABELS.values()]
        indices = torch.tensor([candidates.index(t.tolist()) for t in tokens.split(sizes.tolist())])
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        augmented = x
        if recipe == "contrast":
            # One mask per utterance, shared across time. No frame labels inferred.
            augmented = F.dropout1d(x.transpose(1, 2), p=.12).transpose(1, 2)
        pred = model(augmented)
        if arm == "direct":
            # Weak terminal bag. Do not assign word boundaries to individual frames.
            indices_end = lengths[:, None] - torch.arange(1, terminal_span+1)
            tail = pred[indices_end, torch.arange(len(x))[:, None]]
            loss = F.cross_entropy(tail.reshape(-1, 3), labels.repeat_interleave(terminal_span))
            if background is not None:
                bg = model(background)[:, 0]
                loss = loss + .3 * F.cross_entropy(bg, torch.zeros(len(bg), dtype=torch.long))
        else:
            logp = pred.log_softmax(-1)
            loss = F.ctc_loss(logp, tokens, lengths, sizes)
            if recipe == "contrast":
                # Discriminate complete positive and confusable sequences during training.
                costs = [F.ctc_loss(logp, torch.tensor(t).repeat(len(x), 1), lengths,
                                    torch.full_like(lengths, len(t)), reduction="none")
                         for t in candidates]
                loss = loss + .5 * F.cross_entropy(-torch.stack(costs, dim=1), indices)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    if recipe == "contrast":
        # Fold train-only normalization into the input projection for export.
        with torch.no_grad():
            layer = model.in_proj
            layer.weight.div_(scale)
            layer.bias.sub_(layer.weight @ mean)
    model.eval()
    return losses


def decide(arm, scores):
    if arm == "direct":
        return int(scores[-1].argmax())
    import itertools
    seq = [int(t) for t, _ in itertools.groupby(scores.argmax(-1).tolist()) if t]
    for label, tokens in LABELS.values():
        if label and seq == tokens:
            return label
    return 0


def scores_for(arm, outputs, labels):
    matrix = [[0]*3 for _ in range(3)]
    for scores, truth in zip(outputs, labels):
        matrix[int(truth)][decide(arm, scores)] += 1
    return matrix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=1212)
    p.add_argument("--recipe", choices=("baseline", "contrast"), default="baseline")
    p.add_argument("--continuous-background", action="store_true")
    p.add_argument("--terminal-span", type=int, choices=(1, 5), default=1)
    args = p.parse_args()
    if args.continuous_background and args.recipe != "contrast":
        p.error("--continuous-background requires --recipe contrast")
    if not 1 <= args.steps <= 500 or not (args.dry_run or args.output):
        p.error("supply 1..500 steps and a new --output or --dry-run")
    sys.path[:0] = [str(ROOT), str(ROOT / "training")]
    groups, audit = corpus(args.data)
    counts = {k: dict(Counter(r[3] for r in rows)) for k, rows in groups.items()}
    print(counts, flush=True)
    if args.dry_run:
        return
    import torch
    from research.direct_fit.runner import paired_models
    from research.direct_kws.model import DirectKWSSpec
    from tools.codex_assets import npu_tcn
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    spec = DirectKWSSpec(64, (3,)*7, (1, 2, 4, 8, 16, 32, 64))
    batches = {k: acoustic(torch, rows) for k, rows in groups.items()}
    report = dict(scope="observed-synthetic-weak-label-v1", product_qualified=False,
                  ipu_tested=False, catalog_sha256=CATALOG, classes=counts,
                  spec=spec.to_dict(), steps=args.steps, seed=args.seed, recipe=args.recipe, arms={},
                  torch=str(torch.__version__), audit=audit["identity_disjointness"],
                  sources={name: sha((ROOT / name).read_bytes()) for name in (
                      "tools/codex_assets/npu_pair.py", "tools/codex_assets/npu_tcn.py",
                      "research/direct_kws/model.py", "research/candidate_encoders/torch_models.py",
                      "research/direct_fit/runner.py", "training/frontend.py",
                      "training/frontend_spec.py", "training/audit_dataset.py")})
    report["continuous_background"] = args.continuous_background
    report["direct_terminal_span"] = args.terminal_span
    for arm, model in paired_models(spec, args.seed, torch).items():
        torch.manual_seed(args.seed)
        bg = (background_stream(torch, groups["train"])
              if args.continuous_background and arm == "direct" else None)
        losses = fit(torch, model, arm, batches["train"], args.steps, args.recipe, bg,
                     args.terminal_span if arm == "direct" else 1)
        with torch.no_grad():
            metrics, streams = {}, []
            for split, (x, lengths, labels, _, _) in batches.items():
                pred = model(x)
                metrics[split] = scores_for(arm, [pred[:n, i] for i, n in enumerate(lengths)], labels)
                streams.extend(x[i:i+1, :n] for i, n in enumerate(lengths))
            graph = npu_tcn.export_graph(torch, model, 2)
            parity = npu_tcn.compare(torch, model, graph, 2, streams)
        identity = [{k: r[k] for k in ("file_sha256", "pcm_sha256", "frames", "source_id")}
                    for r, *_ in groups["train"]]
        path = args.output / (arm + ".pt")
        torch.save(dict(scope=report["scope"], training=identity, arm=arm, spec=spec.to_dict(),
                        catalog_sha256=CATALOG, state_dict=model.state_dict(),
                        product_export_compatible=False), path)
        (args.output / (arm + ".onnx")).write_bytes(graph)
        report["arms"][arm] = dict(loss=[losses[0], losses[-1]], confusion=metrics,
                                   checkpoint_sha256=sha(path.read_bytes()),
                                   graph_sha256=sha(graph), parity=parity)
        print(arm, losses[0], losses[-1], metrics, flush=True)
    (args.output / "pair.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
