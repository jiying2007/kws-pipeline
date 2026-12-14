"""Same PCM, C frontend and CTC decoder for QDQ and IFORD offline comparisons."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import npu_iford, npu_observer, npu_pcm, npu_ptq
from tools.codex_assets import pcr02_r4_pair as pair

BUILD = ROOT/"build"


def probes():
    yield from npu_observer.scenes()
    yield from npu_pcm.corpus(BUILD/"data-publish/kws-data-20260930")
    transfer = pair.transfer(BUILD)
    for source, cond, label, pcm in transfer:
        yield source+"_"+cond, label, pcm


def score(rows):
    groups = defaultdict(lambda: [0]*6)
    for item in rows:
        label = item["label"]
        ids = [k for _, k in item["events"]]
        name = item["name"]
        if name.endswith(("_tail_0", "_tail_250")):
            name = name.split("_", 1)[1]
        counts = groups[name]
        counts[0] += int(label == 1 and ids == [1])
        counts[1] += int(label == 2 and ids == [2])
        counts[2] += len(ids) if label <= 0 else 0
        counts[3] += int(label > 0 and bool(ids) and ids != [label])
        counts[4] += int(label > 0)
        counts[5] += int(label <= 0)
    return dict(groups)


def simulator(directory):
    import calibrator_custom as sdk
    import numpy as np
    sdk.set_soc_version("iford")
    if sdk.utils.get_sdk_version() != "S02":
        raise ValueError("SDK mismatch")
    model = directory/"compact.img"
    digest = npu_pcm.sha(model.read_bytes())
    manifest = json.loads((directory/"artifacts.json").read_text())
    if digest != manifest["compact.img"]:
        raise ValueError("IFORD digest mismatch")
    engine = sdk.offline_simulator(str(model.resolve()), input_config=str(npu_iford.CONFIG),
                                   show_log=False)
    def run(bridge, features):
        state = np.zeros((1, 1, 254, 64), np.float32)
        parts = []
        for block, n in npu_iford.frames(features):
            engine.set_input(0, block)
            engine.set_input(1, state)
            engine.invoke()
            out, state = (engine.get_output(i).copy() for i in range(2))
            if (out.shape != (1, 1, 2, 5) or state.shape != (1, 1, 254, 64)
                    or not np.isfinite(state).all()):
                raise ValueError("invalid IPU output")
            parts.append(out[0, 0, :n])
        logits = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
        ids = np.empty(len(logits), dtype=np.uint8)
        if bridge.lib.r4_decode(logits, len(logits), ids):
            raise ValueError("invalid CTC output")
        return [[i, int(k)] for i, k in enumerate(ids) if k]
    return digest, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--bridge", type=Path, default=BUILD/"npu-r7/bridge.so")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.report and not args.dry_run:
        parser.error("--report required")
    data = list(probes())
    if args.dry_run:
        print("streams", len(data))
        return
    bridge = pair.Bridge(args.bridge)
    if args.offline:
        digest, run = simulator(args.model)
    else:
        manifest = json.loads((args.model/"ptq.json").read_text())
        digest = manifest["arms"]["ctc"]["sha256"]
        runner = npu_ptq.session(pair.scenes.verified(args.model/"ctc.qdq.onnx", digest))
        def run(bridge, features):
            return bridge.events(runner, features)
    results = [dict(name=name, label=label, pcm=npu_pcm.sha(pcm),
                    events=run(bridge, bridge.features(pcm))) for name, label, pcm in data]
    report = dict(model=digest, offline=args.offline, bridge=npu_pcm.sha(args.bridge.read_bytes()),
                  board=False, scores=score(results), results=results)
    with args.report.open("x") as out:
        json.dump(report, out, indent=2)
    print(report["scores"])


if __name__ == "__main__":
    main()
