"""IFORD R1 incremental model verification with independent state feedback."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import iford_stream as stream, npu_pair, npu_ptq

CONFIG = ROOT/"configs/research/iford-stream.ini"
CHUNK = 10
CACHE = (1, 1, 11, 128)


def check_ports(engine):
    for ports, name, prefix, width in (
            (engine.get_input_details(), "features", "state", 400),
            (engine.get_output_details(), "logits", "next", 2601)):
        expected = [(name, (1, 1, CHUNK, width))]+[(prefix+str(k), CACHE) for k in range(4)]
        actual = [(p["name"], tuple(p["shape"])) for p in ports]
        if actual != expected:
            raise ValueError(("unexpected stream ports", actual))


def invoke(engine, inputs):
    import numpy as np
    for i, x in enumerate(inputs):
        engine.set_input(i, x)
    engine.invoke()
    outputs = [engine.get_output(i).copy() for i in range(5)]
    for i, row in enumerate(outputs):
        if row.shape != (CACHE if i else (1, 1, CHUNK, 2601)) or not np.isfinite(row).all():
            raise ValueError("bad streaming output")
    return outputs


def evaluate(engine, reference, x, feeds=None):
    import numpy as np
    cache = [np.zeros(CACHE, np.float32) for _ in range(4)]
    baseline = [v.copy() for v in cache]
    expected, actual = [], []
    peak = 0.
    for j in range(0, len(x), CHUNK):
        n = min(CHUNK, len(x)-j)
        block = np.zeros((1, 1, CHUNK, 400), np.float32)
        block[0, 0, :n] = x[j:j+n]
        if feeds is not None:
            feeds.append([block, *cache])
        result, *cache = invoke(engine, [block, *cache])
        data = {"features": block.transpose(0, 3, 1, 2)}
        data.update({f"state{i}": v.transpose(0, 3, 1, 2) for i,v in enumerate(baseline)})
        y, *baseline = [v.transpose(0, 2, 3, 1) for v in reference.run(None, data)]
        peak = max(peak, *(float(np.abs(a-b).max()) for a,b in zip(cache, baseline)))
        expected.append(y[0, 0, :n])
        actual.append(result[0, 0, :n])
    return np.concatenate(expected), np.concatenate(actual), peak


def calibrate(sdk, path, feeds, target, level):
    class Network(sdk.SIM_Calibrator):
        def __init__(self):
            super().__init__()
            self.model = sdk.calibrator(str(path), str(CONFIG), show_log=False)

        def forward(self, inputs):
            return invoke(self.model, inputs)
    if not feeds or target.exists():
        raise ValueError("need training inputs and new calibration target")
    Network().convert(([row] for row in feeds), num_process=1, quant_level=level,
                      mixed_precision="sp", quant_param=None, fix_model=[str(target)])
    if not target.is_file() or not target.stat().st_size:
        raise ValueError("no fixed stream model")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--graph", type=Path, help="matching training-exported streaming ONNX")
    p.add_argument("--feedback", type=Path, help="L5 training states for additional calibration")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--report", type=Path)
    p.add_argument("--calibrate", type=Path)
    p.add_argument("--continuous-calibration", action="store_true",
                   help="also propagate training state across weak, noisy, short-gap speech")
    p.add_argument("--level", choices=("L1", "L2", "L3", "L4", "L5"), default="L1")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.feedback and not args.calibrate:
        p.error("feedback requires calibration")
    if args.offline and args.calibrate:
        p.error("calibration requires float SIM")
    if args.continuous_calibration and not args.calibrate:
        p.error("continuous calibration needs --calibrate")
    if not args.dry_run and (not args.report or args.report.exists()):
        p.error("provide new --report")
    import calibrator_custom as sdk
    import numpy as np
    sdk.set_soc_version("iford")
    if sdk.utils.get_sdk_version() != "S02":
        raise ValueError("wrong SDK")
    path = args.model.resolve()
    engine = (sdk.offline_simulator(str(path), input_config=str(CONFIG), show_log=False)
              if args.offline else sdk.float_simulator(str(path), show_log=False))
    check_ports(engine)
    w = stream.cascade.verify.Window(args.package, args.lib)
    graph = args.graph.read_bytes() if args.graph else stream.model.export(w.raw, chunk=CHUNK)
    runner = npu_ptq.session(graph)
    groups, _ = npu_pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    if args.dry_run:
        print("checked ports, source and weights")
        return
    rows = []
    for _, _, pcm, label, _ in groups["development_a"]+groups["development_b"]:
        x = stream.features(w, pcm+bytes(23040+(-len(pcm))%1280))
        y, z, peak = evaluate(engine, runner, x)
        row = dict(label=label, pcm=npu_pair.sha(pcm), frames=len(x), state_max=peak,
                   logit_max=float(np.abs(y-z).max()), changed=int((y.argmax(1)!=z.argmax(1)).sum()),
                   reference=stream.decode(w, y, CHUNK), events=stream.decode(w, z, CHUNK))
        if not args.offline and (max(peak, row["logit_max"]) > .01 or row["events"] != row["reference"]):
            raise ValueError(row)
        rows.append(row)
    report = dict(rows=rows, graph=npu_pair.sha(graph), config=npu_pair.sha(CONFIG.read_bytes()),
                  model=npu_pair.sha(path.read_bytes()), offline=args.offline, device=False)
    if args.calibrate:
        feeds = []
        for _, _, pcm, _, _ in groups["train"]:
            evaluate(engine, runner, stream.features(w, pcm+bytes(16000)), feeds)
        if args.feedback:
            from tools.codex_assets.iford_incremental43 import L5_DIGEST
            with np.load(args.feedback) as data:
                states, chunks = data["state"], data["x"]
                if (str(data["image"]) != L5_DIGEST or data["pcm"].tolist() !=
                        [npu_pair.sha(row[2]) for row in groups["train"]] or
                        chunks.shape != (len(chunks),10,400) or not len(chunks) or
                        states.shape != (len(chunks),4,11,128) or
                        not np.isfinite(states).all() or not np.isfinite(chunks).all()):
                    raise ValueError("invalid calibration feedback")
                for block, history in zip(chunks, states):
                    feeds.append([block[None,None],*[s[None,None] for s in history]])
                report["feedback"] = npu_pair.sha(args.feedback.read_bytes())
        if args.continuous_calibration:
            rng = np.random.default_rng(46)
            clips = []
            for _,_,pcm,_,_ in groups["train"]:
                wave = np.frombuffer(pcm,dtype="<i2").astype(np.float64)
                wave *= rng.uniform(.12,.65)
                wave = np.pad(wave,(0,int(rng.integers(1000,4800))))
                wave[480:] += .19*wave[:-480]
                wave += rng.normal(0,55,len(wave))
                clips.append(wave.round().clip(-32768,32767).astype("<i2").tobytes())
            evaluate(engine,runner,stream.features(w,b"".join(clips)+bytes(16000)),feeds)
            report["continuous_seed"] = 46
        calibrate(sdk, path, feeds, args.calibrate.resolve(), args.level)
        report.update(train_blocks=len(feeds), level=args.level, fixed=npu_pair.sha(args.calibrate.read_bytes()))
    with args.report.open("x") as out:
        json.dump(report, out, allow_nan=False)
    print("frames", sum(r["frames"] for r in rows), "changed", sum(r["changed"] for r in rows))


if __name__ == "__main__":
    main()
