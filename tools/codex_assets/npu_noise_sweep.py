"""Paired QDQ sensitivity to fresh noise draws on the same development clips."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def evaluate(data, runs):
    sys.path[:0] = [str(ROOT), str(ROOT/"training")]
    import torch
    from frontend import features
    from tools.codex_assets import npu_pair as pair, npu_stress, npu_ptq, npu_events
    torch.set_num_threads(1)
    groups, _ = pair.corpus(data)
    rows = groups["development_a"] + groups["development_b"]
    samples = [(row["intended_text"], pcm, label) for row, _, pcm, label, _ in rows]
    samples.append(("stream", bytes(32000).join(p for _, p, k in samples if not k), -1))
    models = {}
    for run in runs:
        meta = json.loads((run/"dense/ptq.json").read_bytes())
        pair.bound(run/"pair.json", meta["pair_sha256"])
        digest = meta["arms"]["ctc"]["sha256"]
        if digest in models:
            raise ValueError("duplicate model")
        models[digest] = npu_ptq.session(pair.bound(run/"dense/ctc.qdq.onnx", digest))
    results = []
    for draw in range(10):
        for index, (text, pcm, label) in enumerate(samples):
            seed = 8100 + 100*draw + index
            wave = dict(npu_stress.variants(torch, pcm, seed))["white_20dB"]
            x = features(wave).numpy()
            events = {key: npu_events.events("ctc", npu_ptq.replay(model, x))
                      for key, model in models.items()}
            results.append(dict(seed=seed, text=text, pcm=pair.sha(pcm), label=label, events=events))
    metrics = {}
    for key in models:
        metrics[key] = {text: sum(([i for _, i in row["events"][key]] == [row["label"]]
                                  if row["label"] > 0 else len(row["events"][key]))
                                 for row in results if row["text"] == text)
                        for text, _, _ in samples}
    return dict(scope="QDQ synthetic observed development white 20dB", catalog=pair.CATALOG,
                tool=pair.sha(Path(__file__).read_bytes()), metrics=metrics, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not (args.output or args.dry_run):
        parser.error("provide --output or --dry-run")
    report = evaluate(args.data, args.run)
    print(report["metrics"])
    if not args.dry_run:
        with args.output.open("x") as out:
            json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
