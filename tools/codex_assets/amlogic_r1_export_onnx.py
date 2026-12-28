"""Export the frozen R1 acoustic network for static Amlogic compilation.

Feed one window per model frame, oldest features first and newest last.
Left-pad a fresh segment with zero frames and set their validity to 0.
Set validity to 1 for observed frames and discard the window at stream gaps.
The output supplies the 2601 logits for the newest frame.

The stateful variant accepts just the newest frame and a zero-initialized
projection history for each layer. Append the returned projections after
each frame and discard every history at a stream gap.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


MODEL_SHA256 = "63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4"
FEATURES = 400
CLASSES = 2601
HIDDEN = 140
CHANNELS = 128
LAYERS = 4
MEMORY_TAPS = 12
WINDOW = 1 + LAYERS * (MEMORY_TAPS - 1)
PRECISE_CLASSES = [0, 1027, 1401, 1462, 2093]


def export(model_path: Path, output_path: Path, *, stateful: bool = False) -> None:
    payload = model_path.read_bytes()
    if len(payload) != 1960140 or hashlib.sha256(payload).hexdigest() != MODEL_SHA256:
        raise ValueError("Expected the exact R1 qhead8/par4 research model")
    body = np.frombuffer(payload, dtype="<f4", count=390474, offset=88)
    offset = 88 + body.nbytes
    quant = np.frombuffer(payload, dtype="i1", count=CLASSES * HIDDEN, offset=offset)
    offset += quant.nbytes + 4
    scales = np.frombuffer(payload, dtype="<f8", count=CLASSES, offset=offset)
    offset += scales.nbytes
    bias = np.frombuffer(payload, dtype="<f4", count=CLASSES, offset=offset)
    precise = np.frombuffer(payload, dtype="<f4", offset=offset + bias.nbytes)
    head = (quant.reshape(CLASSES, HIDDEN) * scales[:, None]).astype(np.float32)
    head[PRECISE_CLASSES] = precise.reshape(len(PRECISE_CLASSES), HIDDEN)

    nodes = []
    initializers = []

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.ascontiguousarray(value), name=name))
        return name

    def node(op, name, *inputs, **attributes):
        nodes.append(helper.make_node(op, inputs, [name], name=name, **attributes))
        return name

    def affine(name, value, weights, biases=None):
        matrix = constant(f"{name}_weight", weights[:, :, None, None])
        inputs = (value, matrix) if biases is None else (value, matrix, constant(f"{name}_bias", biases))
        return node("Conv", name, *inputs, kernel_shape=[1, 1])

    mean = constant("mean", body[:400].reshape(1, FEATURES, 1, 1))
    inv_std = constant("inv_std", body[400:800].reshape(1, FEATURES, 1, 1))
    value = node("Sub", "centered", "features", mean)
    value = node("Mul", "normalized", value, inv_std)
    value = affine("input_affine", value, body[800:56800].reshape(140, 400), body[56800:56940])
    value = affine("input_expand", value, body[56940:91940].reshape(250, 140), body[91940:92190])
    value = node("Relu", "input_relu", value)

    # A fresh stream has zero projection history at every layer. Masking
    # projected frames also handles biases in the upstream affine layers.
    axis = constant("time_axis", np.array([3], dtype=np.int64))
    end = constant("time_end", np.array([WINDOW], dtype=np.int64))
    inputs = [helper.make_tensor_value_info("features", TensorProto.FLOAT,
                                           [1, FEATURES, 1, 1 if stateful else WINDOW])]
    projection_outputs = []
    if not stateful:
        inputs.append(helper.make_tensor_value_info("valid_frames", TensorProto.FLOAT, [1, 1, 1, WINDOW]))
    for layer in range(LAYERS):
        prefix = f"fsmn{layer}"
        start = 92190 + layer * 65786
        block = body[start : start + 65786]
        value = affine(f"{prefix}_projection", value, block[:32000].reshape(CHANNELS, 250))
        taps = np.concatenate((block[32000:33280].reshape(CHANNELS, 10),
                               block[33280:33536].reshape(CHANNELS, 2)), axis=1)
        taps[:, 9] += 1.0
        if stateful:
            state = f"{prefix}_history"
            inputs.append(helper.make_tensor_value_info(state, TensorProto.FLOAT,
                                                        [1, CHANNELS, 1, MEMORY_TAPS - 1]))
            projection_outputs.append(helper.make_tensor_value_info(value, TensorProto.FLOAT,
                                                                    [1, CHANNELS, 1, 1]))
            kernel = constant(f"{prefix}_memory_weight", taps[:, None, None, :-1])
            previous = node("Conv", f"{prefix}_history_sum", state, kernel,
                            group=CHANNELS, kernel_shape=[1, MEMORY_TAPS - 1])
            newest = constant(f"{prefix}_newest_tap", taps[None, :, None, -1:])
            current = node("Mul", f"{prefix}_current_tap", value, newest)
            value = node("Add", f"{prefix}_memory", previous, current)
        else:
            mask = "valid_frames"
            if layer:
                begin = constant(f"{prefix}_begin", np.array([layer * 11], dtype=np.int64))
                mask = node("Slice", f"{prefix}_mask", mask, begin, end, axis)
            value = node("Mul", f"{prefix}_valid_projection", value, mask)
            kernel = constant(f"{prefix}_memory_weight", taps[:, None, None, :])
            value = node("Conv", f"{prefix}_memory", value, kernel,
                         group=CHANNELS, kernel_shape=[1, MEMORY_TAPS])
        value = affine(f"{prefix}_expand", value, block[33536:65536].reshape(250, CHANNELS),
                       block[65536:])
        value = node("Relu", f"{prefix}_relu", value)

    value = affine("output_affine", value, body[355334:390334].reshape(HIDDEN, 250),
                   body[390334:390474])
    affine("logits", value, head, bias)
    graph = helper.make_graph(
        nodes, "R1-FSMN-STATEFUL" if stateful else "R1-FSMN-CAUSAL-WINDOW", inputs,
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, CLASSES, 1, 1]),
         *projection_outputs],
        initializer=initializers,
    )
    model = helper.make_model(graph, producer_name="kws-pipeline", opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    helper.set_model_props(model, {"r1_qhead8_sha256": MODEL_SHA256,
                                  "provenance_scope": "noncommercial technical research"})
    onnx.checker.check_model(model, full_check=True)
    with output_path.open("xb") as stream:
        stream.write(model.SerializeToString())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Frozen R1 model-int8.r1hq8")
    parser.add_argument("--output", type=Path, required=True, help="New output ONNX file")
    parser.add_argument("--stateful", action="store_true", help="Expose per-layer projection histories")
    args = parser.parse_args()
    export(args.model, args.output, stateful=args.stateful)


if __name__ == "__main__":
    main()
