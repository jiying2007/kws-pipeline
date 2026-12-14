"""Research-only static NCHW graphs for both direct_fit arms. No device writes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import wave

ROOT = Path(__file__).resolve().parents[2]


def candidate():
    from research.direct_kws.model import DirectKWSSpec
    # 137 frames, dense temporal coverage, within the paired fitting limits.
    return DirectKWSSpec(80, (3,) * 8, (1, 2, 4, 8, 16, 32, 4, 1))


def load_source(torch, arm, checkpoint):
    from research.candidate_encoders.torch_models import build_encoder
    from research.direct_kws.model import build_classifier
    if checkpoint is None:
        torch.manual_seed(1212)
        spec = candidate()
        model = (build_classifier(spec) if arm == "direct"
                 else build_encoder(spec.backbone_spec()))
        return model.eval(), {"kind": "random-smoke", "seed": 1212}
    from research.direct_fit.runner import load_model
    model, saved, digest = load_model(checkpoint, ROOT, torch)
    if saved["arm"] != arm or saved["run_status"] != "completed":
        raise ValueError("need a completed matching direct_fit checkpoint")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite checkpoint")
    return model, {"kind": "development-only", "sha256": digest,
                   "data_scope": saved["data_evidence_scope"],
                   "data_sha256": saved["data_sha256"],
                   "coverage": saved["config"]["coverage_mode"]}


def export_graph(torch, model, frames):
    import io
    import onnx
    import torch.nn.functional as F

    class StaticTCN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.source = model

        def forward(self, features, *states):
            def project(x, layer):
                return F.conv2d(x, layer.weight.reshape(
                    layer.out_features, layer.in_features, 1, 1), layer.bias)

            x = F.relu(project(features, self.source.in_proj))
            tails = []
            for block, prev in zip(self.source.blocks, states):
                joined = torch.cat((prev, x), dim=3)
                # Retain inputs, before residual addition. Works also for chunk > history.
                tails.append(joined[:, :, :, frames:])
                dw, pw = block.depthwise, block.pointwise
                y = F.conv2d(joined, dw.weight.unsqueeze(2), dw.bias,
                             groups=dw.groups, dilation=(1, dw.dilation[0]))
                x = x + F.relu(F.conv2d(F.relu(y), pw.weight.unsqueeze(2), pw.bias))
            head = (self.source.classifier if hasattr(self.source, "classifier")
                    else self.source.out_proj)
            return (project(x, head), *tails)

    states = model.init_state(1, device="cpu", dtype=torch.float32)
    if any(s.shape[-1] == 0 for s in states):
        raise ValueError("zero history is unsupported for static IPU inputs")
    args = (torch.zeros(1, 32, 1, frames), *(s.unsqueeze(2) for s in states))
    names = [str(i) for i in range(len(states))]
    buf = io.BytesIO()
    torch.onnx.export(StaticTCN().eval(), args, buf, opset_version=13,
                      input_names=["features"] + ["history_" + i for i in names],
                      output_names=["logits"] + ["next_" + i for i in names])
    graph = onnx.load_from_string(buf.getvalue())
    onnx.checker.check_model(graph, full_check=True)
    return buf.getvalue()


def inputs(torch, directory):
    import numpy as np
    from frontend import features
    rng = torch.Generator().manual_seed(73)
    yield torch.randn((1, 153, 32), generator=rng)
    yield torch.zeros(1, 9, 32)
    if directory is not None:
        files = sorted(directory.glob("*.wav"))
        if not files:
            raise ValueError("no WAV files")
        for path in files:
            with wave.open(str(path), "rb") as src:
                n = src.getnframes()
                if src.getparams()[:3] != (1, 2, 16000) or not 400 <= n <= 960000:
                    raise ValueError("expected mono 16 kHz PCM16, 25 ms to 60 s")
                raw = src.readframes(n)
            if len(raw) != 2 * n:
                raise ValueError("truncated PCM")
            pcm = torch.from_numpy(np.frombuffer(raw, "<i2").astype("float32")) / 32768
            yield features(pcm).unsqueeze(0)


def compare(torch, model, graph, frames, streams):
    import numpy as np
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(graph, opts, providers=["CPUExecutionProvider"])
    ports = session.get_inputs() + session.get_outputs()
    if any(len(p.shape) != 4 or any(type(d) is not int or d < 1 for d in p.shape)
           for p in ports):
        raise ValueError("all ports must be static positive NCHW")
    peak = 0.0
    total = count = 0
    for seq in streams:
        count += 1
        total += seq.size(1)
        state = model.init_state(1, device="cpu", dtype=torch.float32)
        history = [s.unsqueeze(2).numpy() for s in state]
        reference = model(seq).numpy()[:, 0]
        for offset in range(0, seq.size(1), frames):
            part = seq[:, offset:offset + frames]
            n = part.size(1)
            padded = torch.nn.functional.pad(part, (0, 0, 0, frames - n))
            _, state = model.forward_chunk(padded, state)
            feed = {"features": padded.transpose(1, 2).unsqueeze(2).numpy()}
            feed.update({"history_" + str(i): h for i, h in enumerate(history)})
            logits, *history = session.run(None, feed)
            # Only EOF may pad. Discard extra logits and never reuse EOF state.
            actual = logits[0, :, 0, :n].T
            expected = reference[offset:offset + n]
            if len(history) != len(state):
                raise ValueError("missing state")
            for a, b in [(actual, expected)] + [
                    (h, s.unsqueeze(2).numpy()) for h, s in zip(history, state)]:
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError("nonfinite output")
                np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)
                peak = max(peak, float(np.abs(a - b).max()))
            np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
    return {"streams": count, "valid_frames": total, "max_abs_error": peak,
            "ports": {p.name: p.shape for p in ports}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["direct", "ctc"], required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true")
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--frames", type=int, choices=[1, 2, 4], default=2)
    parser.add_argument("--wav-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="verify in memory only")
    args = parser.parse_args()
    if not args.dry_run and args.output is None:
        parser.error("supply a new --output directory or --dry-run")
    sys.path[:0] = [str(ROOT), str(ROOT / "training")]
    import torch
    import onnx
    import onnxruntime
    torch.set_num_threads(1)
    with torch.no_grad():
        model, origin = load_source(torch, args.arm, args.checkpoint)
        graph = export_graph(torch, model, args.frames)
        result = compare(torch, model, graph, args.frames, inputs(torch, args.wav_dir))
    result.update(arm=args.arm, origin=origin, product_qualified=False,
                  ipu_tested=False, chunk_frames=args.frames, frontend="logmel32-400-320",
                  versions=[str(torch.__version__), onnx.__version__, onnxruntime.__version__],
                  parameters=sum(p.numel() for p in model.parameters()),
                  context_frames=1 + sum(b.history_frames for b in model.blocks),
                  operators=sorted({n.op_type for n in onnx.load_from_string(graph).graph.node}),
                  graph_sha256=hashlib.sha256(graph).hexdigest())
    report = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=False)
        with (args.output / "research.onnx").open("xb") as f:
            f.write(graph)
        with (args.output / "report.json").open("x", encoding="utf8") as f:
            f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
