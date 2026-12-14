"""Fixed decoding probe for observed synthetic development audio."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def events(arm, scores):
    import torch
    from research.direct_kws.events import DirectEventHead
    from research.model_comparison.runner import GreedyKeywordDecoder
    if arm == "direct":
        decoder = DirectEventHead([.5, .5], min_consecutive_frames=3, cooldown_frames=50)
    elif arm == "ctc":
        decoder = GreedyKeywordDecoder([
            dict(id=1, tokens=[1, 2, 3, 4], threshold=.5),
            dict(id=2, tokens=[3, 4, 3, 4], threshold=.5)], max_frames=150, cooldown_frames=50)
    else:
        raise ValueError("unknown arm")
    result = []
    for index, probs in enumerate(torch.as_tensor(scores).softmax(-1).tolist()):
        best = max(probs)
        hits = (decoder.accept(probs) if arm == "direct"
                else decoder.accept(probs.index(best), best))
        result.extend((index, h["keyword_id"]) for h in hits)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--packed", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true", help="evaluate without writing")
    args = p.parse_args()
    if not args.output and not args.dry_run:
        p.error("supply a fresh --output file or --dry-run")
    sys.path[:0] = [str(ROOT), str(ROOT / "training")]
    import torch
    from frontend import features
    from tools.codex_assets import npu_pair as pair, npu_ptq as ptq
    torch.set_num_threads(1)
    source = (args.packed / "ptq.json").read_bytes()
    report = json.loads(source)
    if not report["packed"] or report["scope"] != "observed-synthetic-weak-label-v1":
        raise ValueError("expected local synthetic packed experiment")
    groups, _ = pair.corpus(args.data)
    rows = groups["development_a"] + groups["development_b"]
    def extract(pcm):
        return features(torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()/32768).numpy()

    clips = [extract(r[2]) for r in rows]
    negative_stream = extract(bytes(32000).join(r[2] for r in rows if not r[3]))
    result = dict(ptq_sha256=pair.sha(source), tool_sha256=pair.sha(Path(__file__).read_bytes()),
                  scope=report["scope"], product_qualified=False, ipu_tested=False,
                  negative_stream_frames=len(negative_stream), arms={})
    for arm, entry in report["arms"].items():
        result["arms"][arm] = {}
        for kind, digest in (("packed", "fp32_sha256"), ("qdq", "sha256")):
            graph = pair.bound(args.packed / (arm + "." + kind + ".onnx"), entry[digest])
            runner = ptq.session(graph)
            traces = [events(arm, ptq.replay(runner, clip)) for clip in clips]
            ids = [[word for _, word in trace] for trace in traces]
            record = dict(positive_hits=sum(r[3] in found for r, found in zip(rows, ids) if r[3]),
                          positive_exact=sum(found == [r[3]] for r, found in zip(rows, ids) if r[3]),
                          negative_triggers=sum(bool(found) for r, found in zip(rows, ids) if not r[3]),
                          continuous_negative=events(arm, ptq.replay(runner, negative_stream)))
            print(arm, kind, record)
            record["traces"] = [{"pcm_sha256": r[0]["pcm_sha256"], "label": r[3], "events": trace}
                                for r, trace in zip(rows, traces)]
            result["arms"][arm][kind] = record
    if not args.dry_run:
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
