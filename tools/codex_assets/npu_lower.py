"""Lower a verified packed two-frame TCN for S02's dilation limit."""
from __future__ import annotations

import argparse
from pathlib import Path


def lower(graph):
    import onnx
    from onnx import helper, TensorProto
    model = onnx.load_from_string(graph)
    g = model.graph
    shapes = [[d.dim_value for d in x.type.tensor_type.shape.dim] for x in g.input]
    if shapes not in ([[1,32,1,2], [1,64,1,254]], [[1,32,1,13], [1,64,1,254]]):
        raise ValueError("expected two-frame packed graph")
    if shapes[0][-1]==13 and [d.dim_value for d in g.output[0].type.tensor_type.shape.dim]!=[1,6,1,2]:
        raise ValueError("expected six-class logits")
    def constant(name, v):
        g.initializer.append(helper.make_tensor(name, TensorProto.INT64, [1], [v]))
        return name

    nodes = []
    seen = []
    for node in g.node:
        if node.op_type == "Conv":
            attrs = {a.name: a for a in node.attribute}
            d = attrs["dilations"].ints[-1]
            if d > 2:
                if (list(attrs["kernel_shape"].ints) != [1,3] or
                        list(attrs["strides"].ints) != [1,1] or
                        any(attrs["pads"].ints) or attrs["group"].i != 64 or
                        attrs["dilations"].ints[0] != 1):
                    raise ValueError("unexpected temporal kernel")
                # Output t uses x[t], x[t+d], x[t+2d]. For t=0,1 pack
                # each pair contiguously so the same three taps have spacing 2.
                seen.append(d)
                taps = []
                for j in range(3):
                    name = f"tap_{d}_{j}"
                    taps.append(name)
                    inputs = [node.input[0], constant(name+"_start", j*d),
                              constant(name+"_end", j*d+2), constant(name+"_axis", 3)]
                    nodes.append(helper.make_node("Slice", inputs, [name], name=name))
                joined = f"packed_{d}"
                nodes.append(helper.make_node("Concat", taps, [joined], name=joined, axis=3))
                node.input[0] = joined
                attrs["dilations"].ints[-1] = 2
        nodes.append(node)
    if seen != [4,8,16,32,64]:
        raise ValueError("unexpected dilations")
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.dry_run and not args.output:
        p.error("supply a new output or --dry-run")
    import hashlib
    import numpy as np
    import onnxruntime as ort
    raw = args.model.read_bytes()
    graph = lower(raw)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sessions = [ort.InferenceSession(g, opts, providers=["CPUExecutionProvider"]) for g in (raw, graph)]
    rng = np.random.default_rng(1212)
    state = rng.standard_normal((1,64,1,254)).astype(np.float32)
    for _ in range(160):
        feed = dict(features=rng.standard_normal(sessions[0].get_inputs()[0].shape).astype(np.float32), history=state)
        (a, state), (b, test) = [s.run(None, feed) for s in sessions]
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(state, test, atol=2e-5, rtol=2e-5)
    print("verified 160 blocks", hashlib.sha256(raw).hexdigest(), hashlib.sha256(graph).hexdigest())
    if not args.dry_run:
        with args.output.open("xb") as f:
            f.write(graph)


if __name__ == "__main__":
    main()
