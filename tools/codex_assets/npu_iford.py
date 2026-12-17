"""Local IFORD/S02 simulator replay and calibration. No target writes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/research/npu-iford-ctc.ini"


def frames(x, context=0):
    import numpy as np
    if context not in (0,11):
        raise ValueError("unsupported feature context")
    padded = np.pad(x, ((context,1),(0,0)))
    for start in range(0, len(x), 2):
        yield padded[start:start+context+2][None, None], min(2,len(x)-start)


def feedback(sim, reference, x):
    import numpy as np
    h = np.zeros((1, 1, 254, 64), np.float32)
    ref_h = h.copy()
    width = reference.get_inputs()[0].shape[-1]
    for block, n in frames(x, width-2):
        sim.set_input(0, block)
        sim.set_input(1, h)
        sim.invoke()
        logits, state = [sim.get_output(i).copy() for i in range(2)]
        if logits.shape != (1, 1, 2, 6 if width==13 else 5) or state.shape != h.shape:
            raise ValueError("unexpected output dimensions")
        if not np.isfinite(logits).all() or not np.isfinite(state).all():
            raise ValueError("nonfinite IFORD output")
        expected, next_h = reference.run(None, dict(features=block.transpose(0,3,1,2),
                                                  history=ref_h.transpose(0,3,1,2)))
        ref_h = next_h.transpose(0,2,3,1)
        yield (block, h), logits[0,0,:n], expected[0,:,0,:n].T, float(np.abs(state-ref_h).max())
        h = state


def calibrate(sdk, model, target, feeds, config=CONFIG):
    class Network(sdk.SIM_Calibrator):
        def __init__(self):
            super().__init__()
            self.model = sdk.calibrator(str(model), str(config), show_log=False)

        def forward(self, inputs):
            for i, v in enumerate(inputs):
                self.model.set_input(i, v)
            self.model.invoke()
            return [self.model.get_output(i) for i in range(2)]

    if not feeds or target.exists():
        raise ValueError("need nonempty calibration and fresh output")
    net = Network()
    net.convert(([list(row)] for row in feeds), num_process=1, quant_level="L1",
                mixed_precision="sp", quant_param=None, fix_model=[str(target)])
    if not target.is_file() or not target.stat().st_size:
        raise ValueError("no fixed model")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True, help="packed ONNX")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--phase", choices=("float", "fixed", "offline"), required=True)
    p.add_argument("--calibrate", type=Path, help="new fixed SIM output")
    p.add_argument("--report", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not (args.dry_run or args.report) or (args.calibrate and args.phase != "float"):
        p.error("require --report or --dry-run and only calibrate from float")
    sys.path[:0] = [str(ROOT), str(ROOT/"training")]
    import calibrator_custom as sdk
    import numpy as np
    import torch
    from frontend import features
    from tools.codex_assets import npu_pair as pair, npu_ptq as ptq, npu_events
    torch.set_num_threads(1)
    sdk.set_soc_version("iford")
    if sdk.utils.get_sdk_version() != "S02":
        raise ValueError("unexpected SDK family")
    groups, _ = pair.corpus(args.data)
    reference = ptq.session(args.reference.read_bytes())
    model = str(args.model.resolve(strict=True))
    if args.phase == "offline":
        sim = sdk.offline_simulator(model, input_config=str(CONFIG), show_log=False)
    else:
        sim = getattr(sdk, args.phase + "_simulator")(model, show_log=False)
    ports = sim.get_input_details() + sim.get_output_details()
    print([(q["name"], list(q["shape"]), str(q["dtype"])) for q in ports], flush=True)
    width = reference.get_inputs()[0].shape[-1]
    if width not in (2,13):
        raise ValueError("unknown input width")
    shapes = [(1,1,width,32), (1,1,254,64), (1,1,2,6 if width==13 else 5), (1,1,254,64)]
    if [tuple(q["shape"]) for q in ports] != shapes or any(q["dtype"] != np.float32 for q in ports):
        raise ValueError("expected NHWC FP32 I/O")
    rows = groups["development_a"] + groups["development_b"]
    negative = bytes(32000).join(row[2] for row in rows if row[3] == 0)
    def extract(pcm):
        return features(torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()/32768).numpy()
    results = []
    for pcm, label in [(r[2], r[3]) for r in rows] + [(negative, -1)]:
        steps = list(feedback(sim, reference, extract(pcm)))
        a, b = (np.concatenate([s[i] for s in steps]) for i in (1, 2))
        results.append(dict(pcm=pair.sha(pcm), label=label, frames=len(a),
                            logit_error=float(np.abs(a-b).max()), state_error=max(s[3] for s in steps),
                            changes=int((a.argmax(1) != b.argmax(1)).sum()),
                            actual=npu_events.events("ctc", a), reference=npu_events.events("ctc", b)))
    summary = dict(phase=args.phase, sdk=sdk.utils.get_entire_sdk_version(), board_tested=False,
                   feature_frames=width, classes=shapes[2][-1],
                   model=pair.sha(args.model.read_bytes()), reference=pair.sha(args.reference.read_bytes()),
                   config=pair.sha(CONFIG.read_bytes()), tool=pair.sha(Path(__file__).read_bytes()),
                   catalog=pair.CATALOG, results=results)
    print("max errors", max(r["logit_error"] for r in results), max(r["state_error"] for r in results),
          "argmax changes", sum(r["changes"] for r in results),
          "event trace changes", sum(r["actual"] != r["reference"] for r in results), flush=True)
    if args.phase == "float" and any(r["logit_error"] > .001 or r["state_error"] > .001
                                     or r["changes"] or r["actual"] != r["reference"] for r in results):
        raise ValueError("float mismatch; stop before calibration")
    if args.dry_run:
        return
    if args.calibrate:
        data, lengths = pair.acoustic(torch, groups["train"])[:2]
        feeds = [s[0] for x,n in zip(data, lengths) for s in feedback(sim, reference, x[:n].numpy())]
        if not any(h.any() for _,h in feeds):
            raise ValueError("missing nonzero history")
        calibrate(sdk, args.model.resolve(), args.calibrate.resolve(), feeds)
        summary.update(calibration_train_blocks=len(feeds), fixed=pair.sha(args.calibrate.read_bytes()))
    with args.report.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
