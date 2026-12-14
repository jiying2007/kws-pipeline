"""Paced host-only Q7 integration with packed ONNX. No device access."""
import argparse
import ctypes
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_pcm, npu_ptq, npu_observer, pcr02_r4_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--vote", action="store_true")
    parser.add_argument("--student", type=Path, help="R9 student directory next to its .json report")
    parser.add_argument("--scene", action="store_true")
    args = parser.parse_args()
    if args.student and args.vote:
        parser.error("--student requires a single-path host")
    import numpy as np
    samples = list(npu_observer.scenes() if args.scene else
                   npu_pcm.corpus(ROOT/"build/data-publish/kws-data-20260930"))
    data = ROOT/"build/npu-r6-observer"/("scene.pcm5" if args.scene else "pair.pcm5")
    if data.read_bytes() != npu_pcm.encode(samples):
        raise ValueError("R6 PCM drift")
    model = ROOT/"build/npu-r4-noise-1212/dense/ctc.qdq.onnx"
    digest = pcr02_r4_pair.MODELS["1212"][0]
    ref_path = ROOT/"build/npu-r7/base.json"
    if args.student:
        model = args.student/"dense/ctc.qdq.onnx"
        ref_path = args.student.with_suffix(".json")
        meta = json.loads((args.student/"dense/ptq.json").read_text())
        digest = meta["arms"]["ctc"]["sha256"]
    raw = pcr02_r4_pair.scenes.verified(model, digest)
    reference = json.loads(ref_path.read_text())
    if reference["model"] != npu_pcm.sha(raw):
        raise ValueError("unexpected QDQ baseline")
    graphs = [raw]
    if args.vote:
        from tools.codex_assets.npu_r8_consensus import MODELS, R8
        reference = json.loads((R8/"consensus.json").read_text())
        if len(reference["members"]) != 3 or reference["members"][0] != npu_pcm.sha(raw):
            raise ValueError("wrong vote members")
        for folder, digest in zip(MODELS[1:], reference["members"][1:]):
            graphs.append(pcr02_r4_pair.scenes.verified(folder/"dense/ctc.qdq.onnx", digest))
    records = reference["results"][:40] if args.scene else reference["results"][40:66]
    if [r["pcm"] for r in records] != [npu_pcm.sha(p) for _, _, p in samples]:
        raise ValueError("incorrect ordering")
    if args.dry_run:
        print(len(samples), "verified R6 streams")
        return
    runners = [npu_ptq.session(g) for g in graphs]
    calls = 0
    ptr = ctypes.POINTER(ctypes.c_float)
    callback = ctypes.CFUNCTYPE(ctypes.c_int, ptr, ptr, ptr)
    errors = []

    @callback
    def infer(x, history, scores):
        nonlocal calls
        try:
            runner = runners[calls % len(runners)]
            calls += 1
            feat = np.ctypeslib.as_array(x, shape=(2, 32))
            cache = np.ctypeslib.as_array(history, shape=(1, 64, 1, 254))
            out, state = runner.run(None, {"features": feat.T[None, :, None, :], "history": cache})
            if not np.isfinite(out).all() or not np.isfinite(state).all():
                raise ValueError("nonfinite inference")
            cache[:] = state
            np.ctypeslib.as_array(scores, shape=(2, 5))[:] = out[0, :, 0, :].T
            return 0
        except Exception as exc:
            errors.append(str(exc))
            return 1

    lib = ctypes.CDLL(str(args.bridge.resolve()))
    if lib.q7_paths() != len(runners):
        raise ValueError("bridge path count mismatch")
    host = lib.q7_host
    host.argtypes = [callback, ctypes.c_char_p, ctypes.c_char_p]
    host.restype = ctypes.c_int
    if host(infer, bytes(data), bytes(args.trace)):
        raise RuntimeError(errors or "Q7 replay failed")
    report = npu_observer.timeline(args.trace, samples)
    expected = [[[k, 400+frame*320] for frame, k in r["events"]] for r in records]
    if report["events"] != expected or not report["producer_handoff_ms"]:
        raise ValueError("Q7 timing or event mismatch")
    if calls != len(graphs)*sum((max(0, 1+(len(p)//2-400)//320)+1)//2 for _, _, p in samples):
        raise ValueError("unexpected inference count")
    report.update(host_only=True, model=reference["model"], calls=calls,
                  members=[npu_pcm.sha(g) for g in graphs],
                  bridge=npu_pcm.sha(args.bridge.read_bytes()))
    with args.trace.with_suffix(".json").open("x") as out:
        json.dump(report, out, indent=2)
    print(report["packets"], report["blocks"], report["peak"], report["misses"])


if __name__ == "__main__":
    main()
