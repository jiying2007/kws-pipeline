"""Offline, research-only R1 FSMN verification window for IFORD S02."""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = "63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4"
TABLE = "49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49"
CONFIG = ROOT/"configs/research/iford-fsmn.ini"
FRAMES = 80
SAMPLES = 720 + (FRAMES-1)*480


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("R1 identity mismatch: " + path.name)
    return raw


def export(raw, *, chunk=None):
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as tp
    w = np.frombuffer(raw, "<f4", 390474, 88)
    nodes, params = [], []
    inputs, outputs = [], []
    if chunk is not None:
        if type(chunk) is not int or not 1 <= chunk <= FRAMES:
            raise ValueError("invalid streaming chunk")
        for name, value in (("start", chunk), ("stop", chunk+11), ("axis", 3)):
            params.append(nh.from_array(np.array([value], dtype=np.int64), name))
    def conv(x, name, weights, bias=None, groups=1, left=0):
        args = [x, name+"_w"]
        params.append(nh.from_array(weights.astype("float32"), args[-1]))
        if bias is not None:
            args.append(name+"_b")
            params.append(nh.from_array(bias.astype("float32"), args[-1]))
        nodes.append(h.make_node("Conv", args, [name], name=name, group=groups,
                                 kernel_shape=[1, weights.shape[-1]], strides=[1, 1],
                                 dilations=[1, 1], pads=[0, left, 0, 0]))
        return name

    def linear(x, name, start, ni, no, bias=True, relu=False):
        end = start+ni*no
        y = conv(x, name, w[start:end].reshape(no, ni, 1, 1), w[end:end+no] if bias else None)
        if relu:
            nodes.append(h.make_node("Relu", [y], [name+"_relu"], name=name+"_relu"))
            y = name+"_relu"
        return y

    x = linear("features", "input1", 800, 400, 140)
    x = linear(x, "input2", 56940, 140, 250, relu=True)
    for layer in range(4):
        offset = 92190+layer*65786
        x = linear(x, f"project{layer}", offset, 250, 128, bias=False)
        # C cache[0..10] and the current projection form a causal FIR.
        taps = np.concatenate((w[offset+32000:offset+33280].reshape(128, 10),
                               w[offset+33280:offset+33536].reshape(128, 2)), axis=1)
        taps[:, 9] += 1
        if chunk is not None:
            # Cache projections, not filtered outputs. The final 11 frames
            # include part of the previous state for chunks shorter than 11.
            state, update, history = (f"{key}{layer}" for key in ("state", "next", "history"))
            inputs.append(h.make_tensor_value_info(state, tp.FLOAT, [1, 128, 1, 11]))
            outputs.append(h.make_tensor_value_info(update, tp.FLOAT, [1, 128, 1, 11]))
            nodes.append(h.make_node("Concat", [state, x], [history], axis=3, name=history))
            nodes.append(h.make_node("Slice", [history, "start", "stop", "axis"], [update], name=update))
            x = history
        x = conv(x, f"memory{layer}", taps[:, None, None, :], groups=128, left=11 if chunk is None else 0)
        x = linear(x, f"expand{layer}", offset+33536, 128, 250, relu=True)
    x = linear(x, "project_out", 355334, 250, 140)
    pos = 88+390474*4
    head = np.frombuffer(raw, "i1", 2601*140, pos).reshape(2601, 140)
    pos += head.size + 4
    head = head * np.frombuffer(raw, "<f8", 2601, pos)[:, None]
    pos += 2601*8
    bias = np.frombuffer(raw, "<f4", 2601, pos)
    head[[0, 1027, 1401, 1462, 2093]] = np.frombuffer(raw, "<f4", offset=pos+2601*4).reshape(5, 140)
    conv(x, "logits", head[:, :, None, None], bias)
    graph = h.make_graph(nodes, "r1_verify",
                         [h.make_tensor_value_info("features", tp.FLOAT, [1, 400, 1, chunk or FRAMES]), *inputs],
                         [h.make_tensor_value_info("logits", tp.FLOAT, [1, 2601, 1, chunk or FRAMES]), *outputs], params)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--chunk", type=int, choices=range(1, FRAMES+1), metavar="FRAMES",
                   help="Export causal streaming graph with four per-stream caches (1..80)")
    p.add_argument("--frontend", type=Path, help="Export 800 normalization floats and the fbank tables")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    raw = checked(args.package/"weights/model.r1hq8", MODEL)
    tables = checked(args.package/"weights/frontend.f32le", TABLE)
    if args.dry_run:
        print("verified R1 weights and frontend")
        return
    if not args.output:
        p.error("need --output")
    graph = export(raw, chunk=args.chunk)
    if args.frontend:
        with args.frontend.open("xb") as f:
            f.write(raw[88:3288]+tables)
    with args.output.open("xb") as f:
        f.write(graph)
    print(hashlib.sha256(graph).hexdigest())


if __name__ == "__main__":
    main()
