"""Host-only Conv QDQ comparison for a trusted local npu_pair experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def session(graph):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])


def packed_graph(graph, channels=64):
    """Combine histories only. Preserve input, output and independent layer order."""
    import onnx
    from onnx import helper, TensorProto
    if channels not in (64, 96, 128, 192):
        raise ValueError("unsupported experiment channels")
    model = onnx.load_from_string(graph)
    g = model.graph
    widths = []
    for i, port in enumerate(g.input[1:]):
        dims = [d.dim_value for d in port.type.tensor_type.shape.dim]
        if (port.name != f"history_{i}" or dims[:3] != [1, channels, 1] or
                g.output[i+1].name != f"next_{i}" or
                g.output[i+1].type != port.type):
            raise ValueError("state ABI mismatch")
        widths.append(dims[3])
    if widths != [2, 4, 8, 16, 32, 64, 128] or len(g.output) != 8:
        raise ValueError("need the 255-frame pair")
    shape = [1, channels, 1, sum(widths)]
    g.initializer.append(helper.make_tensor("widths", TensorProto.INT64, [7], widths))
    g.node.insert(0, helper.make_node("Split", ["history", "widths"],
                                     [p.name for p in g.input[1:]], axis=3))
    g.node.append(helper.make_node("Concat", [p.name for p in g.output[1:]], ["next"], axis=3))
    for ports, name in ((g.input, "history"), (g.output, "next")):
        del ports[1:]
        ports.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def replay(runner, sequence, calibration=None, control=None, stride=12):
    import numpy as np
    ports = runner.get_inputs()
    states = [np.zeros(p.shape, dtype=np.float32) for p in ports[1:]]
    outputs = []
    width = ports[0].shape[-1]
    context = 11 if width==13 and runner.get_outputs()[0].shape==[1,6,1,2] else 0
    padded = np.pad(sequence, ((context,0),(0,0))) if context else sequence
    step = width-context
    for start in range(0, len(sequence), step):
        x = padded[start:start+width]
        block = np.pad(x, ((0, width-len(x)), (0, 0))).T[None, :, None, :]
        feed = {p.name: v for p, v in zip(ports, [block, *states])}
        if calibration is not None and (start % (step*stride) == 0 or start+step >= len(sequence)):
            calibration.append(feed)
        logits, *states = runner.run(None, feed)
        if control is not None:
            parts = np.split(feed["history"], [2, 6, 14, 30, 62, 126], axis=3)
            original, *tails = control.run(None, dict(zip(
                [p.name for p in control.get_inputs()], [block, *parts])))
            np.testing.assert_allclose(logits, original, rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose(states[0], np.concatenate(tails, axis=3),
                                       rtol=2e-5, atol=2e-5)
        if len(states) != len(ports)-1 or not all(np.isfinite(v).all() for v in [logits, *states]):
            raise ValueError("invalid stream outputs")
        outputs.append(logits[0, :, 0, :len(x)-context].T)
    return np.concatenate(outputs)


def quantize(graph, feeds, target, float_head=False, expected_convs=16):
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = iter(feeds)

        def get_next(self):
            return next(self.items, None)

    exclude = []
    if float_head:
        exclude = [n.name for n in onnx.load_from_string(graph).graph.node
                   if n.op_type == "Conv" and "logits" in n.output]
        if len(exclude) != 1 or not exclude[0]:
            raise ValueError("ambiguous classifier")
    with tempfile.TemporaryDirectory() as tmp:
        inferred = str(Path(tmp) / "inferred.onnx")
        original = Path(tmp) / "input.onnx"
        original.write_bytes(graph)
        quant_pre_process(str(original), inferred, skip_optimization=True,
                          skip_symbolic_shape=True)
        quantize_static(inferred, str(target), Reader(), op_types_to_quantize=["Conv"],
                        nodes_to_exclude=exclude, per_channel=True,
                        weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)
    onnx.checker.check_model(str(target), full_check=True)
    nodes = onnx.load(str(target)).graph.node
    dequant = {n.output[0] for n in nodes if n.op_type == "DequantizeLinear"}
    conv = [n for n in nodes if n.op_type == "Conv" and n.name not in exclude]
    if len(conv) != expected_convs-len(exclude) or any(not set(n.input[:2]) <= dequant for n in conv):
        raise ValueError("incomplete convolution QDQ coverage")
    return len(conv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--float-head", action="store_true")
    parser.add_argument("--stride", type=int, choices=(1, 4, 12), default=12)
    args = parser.parse_args()
    if not args.dry_run and not args.output:
        parser.error("need new --output or --dry-run")
    sys.path[:0] = [str(ROOT), str(ROOT / "training")]
    from tools.codex_assets import npu_pair as pair
    import numpy as np
    import torch
    import onnxruntime
    torch.set_num_threads(1)
    raw = (args.pair / "pair.json").read_bytes()
    source = json.loads(raw)
    if source["catalog_sha256"] != pair.CATALOG or source["scope"] != "observed-synthetic-weak-label-v1":
        raise ValueError("wrong experiment")
    groups, _ = pair.corpus(args.data)
    arms = ("ctc",) if isinstance(source.get("recipe"), dict) else ("direct", "ctc")
    if set(source["arms"]) != set(arms):
        raise ValueError("unexpected experiment arms")
    graphs = {arm: pair.bound(args.pair / (arm + ".onnx"), source["arms"][arm]["graph_sha256"])
              for arm in arms}
    if args.dry_run:
        print("verified pair and corpus")
        return
    batches = {key: pair.acoustic(torch, rows) for key, rows in groups.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(pair_sha256=pair.sha(raw), scope=source["scope"], calibration_split="train",
                  ipu_tested=False, product_qualified=False, ort=onnxruntime.__version__, arms={})
    report["packed"] = args.packed
    report.update(float_head=args.float_head, stride=args.stride,
                  tool_sha256=pair.sha(Path(__file__).read_bytes()))
    for arm, graph in graphs.items():
        control = None
        if args.packed:
            control = session(graph)
            graph = packed_graph(graph, (source.get("recipe") or {}).get("channels", 64)
                                 if isinstance(source.get("recipe"), dict) else 64)
            (args.output / (arm + ".packed.onnx")).write_bytes(graph)
        float_runner = session(graph)
        feeds = []
        train, lengths = batches["train"][:2]
        for x, n in zip(train, lengths):
            replay(float_runner, x[:n].numpy(), feeds, stride=args.stride)
        if not any(np.any(row["history" if args.packed else "history_0"]) for row in feeds):
            raise ValueError("calibration lacks live history")
        path = args.output / (arm + ".qdq.onnx")
        count = quantize(graph, feeds, path, args.float_head)
        quant = session(path.read_bytes())
        record = dict(calibration_blocks=len(feeds), conv_count=count, sha256=pair.sha(path.read_bytes()),
                      fp32_sha256=pair.sha(graph),
                      bytes=path.stat().st_size, fp32_bytes=len(graph), comparisons={})
        for key, (data, sizes, labels, _, _) in batches.items():
            values = [[replay(runner, x[:n].numpy(), control=control if runner is float_runner else None)
                       for x, n in zip(data, sizes)]
                      for runner in (float_runner, quant)]
            fp, q = map(np.concatenate, values)
            matrices = [pair.scores_for(arm, rows, labels) for rows in values]
            if matrices[0] != source["arms"][arm]["confusion"][key]:
                raise ValueError("source FP32 decisions changed")
            record["comparisons"][key] = dict(
                frames=len(fp), changed_frames=int((fp.argmax(1) != q.argmax(1)).sum()),
                max_abs_error=float(np.max(np.abs(fp-q))), fp32=matrices[0], qdq=matrices[1],
                changed_clips=sum(pair.decide(arm, a) != pair.decide(arm, b)
                                  for a, b in zip(*values)))
        report["arms"][arm] = record
        print(arm, count, record["bytes"], record["comparisons"], flush=True)
    (args.output / "ptq.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
