"""R1 fixed-window validation and S02 calibration. No device access."""
import argparse
import ctypes as c
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets.iford_fsmn import CONFIG, MODEL, TABLE, FRAMES, SAMPLES, checked


class Window:
    def __init__(self, package, lib):
        import numpy as np
        self.raw = checked(package/"weights/model.r1hq8", MODEL)
        self.tables = checked(package/"weights/frontend.f32le", TABLE)
        self.table = np.frombuffer(self.tables, "<f4").astype(np.float64)
        self.norm = np.frombuffer(self.raw, "<f4", 800, 88).reshape(2, 400)
        self.lib = c.CDLL(str(lib.resolve()))
        ptr = np.ctypeslib.ndpointer
        self.lib.window_features.argtypes = [c.c_char_p, c.c_size_t, ptr(np.float64), ptr(np.float32)]
        self.lib.window_reference.argtypes = [c.c_char_p, c.c_size_t, c.c_char_p, c.c_char_p,
                                              c.c_size_t, ptr(np.float64)]
        self.lib.window_decode.argtypes = [ptr(np.float32, flags="C_CONTIGUOUS"), c.c_size_t, ptr(np.uint8)]

    def features(self, pcm):
        import numpy as np
        if not 1440 <= len(pcm) <= 2*SAMPLES or len(pcm)%2:
            raise ValueError("bad window")
        v = np.zeros((1, 1, FRAMES, 400), np.float32)
        n = self.lib.window_features(pcm, len(pcm), self.table, v)
        if n != 1 + (len(pcm)//2-720)//480:
            raise ValueError("feature count mismatch")
        v[0, 0, :n] = (v[0, 0, :n]-self.norm[0])*self.norm[1]
        if not np.isfinite(v).all():
            raise ValueError("nonfinite features")
        return v, n

    def reference(self, pcm, n):
        import numpy as np
        y = np.empty((FRAMES, 2601), np.float64)
        if self.lib.window_reference(self.raw, len(self.raw), self.tables, pcm, len(pcm), y) != n:
            raise ValueError("C reference failed")
        return y[:n]

    def events(self, y):
        import numpy as np
        y = np.ascontiguousarray(y, dtype=np.float32)
        ids = np.zeros(len(y), dtype=np.uint8)
        if y.shape != (len(y), 2601) or self.lib.window_decode(y, len(y), ids):
            raise ValueError("bad logits")
        return [(int(i), int(ids[i])) for i in np.flatnonzero(ids)]


def simulator(path, offline):
    import calibrator_custom as sdk
    import numpy as np
    sdk.set_soc_version("iford")
    if sdk.utils.get_sdk_version() != "S02":
        raise ValueError("wrong SDK")
    if offline:
        engine = sdk.offline_simulator(str(path.resolve()), input_config=str(CONFIG), show_log=False)
    else:
        engine = sdk.float_simulator(str(path.resolve()), show_log=False)
    ports = engine.get_input_details()+engine.get_output_details()
    if [tuple(p["shape"]) for p in ports] != [(1,1,FRAMES,400), (1,1,FRAMES,2601)]:
        raise ValueError(str(ports)[:500])

    def run(x):
        engine.set_input(0, x)
        engine.invoke()
        y = engine.get_output(0).copy()
        if y.shape != (1,1,FRAMES,2601) or not np.isfinite(y).all():
            raise ValueError("bad simulator result")
        return y[0, 0]
    return run


def calibrate(path, target, inputs):
    import calibrator_custom as sdk
    if target.exists():
        raise ValueError("use a new output")
    class Net(sdk.SIM_Calibrator):
        def __init__(self):
            super().__init__()
            self.model = sdk.calibrator(str(path.resolve()), str(CONFIG), show_log=False)

        def forward(self, x):
            self.model.set_input(0, x)
            self.model.invoke()
            return [self.model.get_output(0)]
    Net().convert(([v] for v in inputs), num_process=1, quant_level="L1",
                  mixed_precision="sp", quant_param=None, fix_model=[str(target.resolve())])
    if not target.is_file():
        raise RuntimeError("no calibrated model")


def check_adapted(raw, report):
    """Only allow the trained wo filter to differ from the pinned R1 graph."""
    import onnx
    from tools.codex_assets import npu_pair, npu_r9_distill as kd
    from tools.codex_assets.iford_adapt import HAO, WO, WO4
    if ((report["base"],report["token"]) not in ((kd.R1,WO),(WO4,HAO)) or report["catalog"] != npu_pair.CATALOG or
            report["split"] != "train" or
            report["graph"] != npu_pair.sha(raw)):
        raise ValueError("invalid adaptation provenance")
    graph = onnx.load_from_string(raw)
    return graph


def verify_filter(graph, base, token=2093):
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
    original = onnx.load_from_string(base)
    def head(net):
        return next(p for p in net.graph.initializer if p.name == "logits_w")
    param = head(graph)
    w = nh.to_array(param).copy()
    if not np.isfinite(w).all():
        raise ValueError("nonfinite filter")
    w[token] = nh.to_array(head(original))[token]
    param.CopyFrom(nh.from_array(w, param.name))
    if graph.SerializeToString() != base:
        raise ValueError("unexpected adapted parameters")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--graph", required=True, type=Path)
    p.add_argument("--adapt-report", type=Path, help="Validate adapted wo head against its ONNX logits")
    p.add_argument("--parent", type=Path, help="Pinned wo4 ONNX parent for hao training")
    p.add_argument("--sim", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--calibrate", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.calibrate and (args.offline or not args.sim):
        p.error("need float simulator for calibration")
    import numpy as np
    from tools.codex_assets import npu_pair, npu_ptq
    w = Window(args.package, args.lib)
    graph = args.graph.read_bytes()
    tokens = []
    if args.adapt_report:
        from tools.codex_assets.iford_fsmn import export
        from tools.codex_assets.iford_adapt import HAO, WO, WO4
        report = json.loads(args.adapt_report.read_bytes())
        parent = export(w.raw)
        tokens = [WO]
        if report["token"] == HAO:
            if not args.parent:
                p.error("hao requires --parent")
            parent = npu_pair.bound(args.parent, WO4)
            tokens.append(HAO)
        verify_filter(check_adapted(graph, report), parent, report["token"])
    ort = npu_ptq.session(graph)
    groups, _ = npu_pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    if args.dry_run:
        return
    if not args.report:
        p.error("need --report")
    sim = simulator(args.sim, args.offline) if args.sim else None
    rows = []
    for _, _, pcm, label, _ in groups["development_a"]+groups["development_b"]:
        clip = (pcm+bytes(16000))[:2*SAMPLES]
        v, n = w.features(clip)
        ref = w.reference(clip, n)
        y = ort.run(None, {"features": v.transpose(0,3,1,2)})[0][0,:,0,:n].T
        if args.adapt_report:
            # Only adapted classes lack a matching C reference.
            ref[:,tokens] = y[:,tokens]
        pred = sim(v)[:n] if sim else y
        row = dict(label=label, frames=n, ort_max=float(np.max(np.abs(y-ref))),
                   sim_max=float(np.max(np.abs(pred-ref))),
                   changed=int((pred.argmax(1)!=ref.argmax(1)).sum()),
                   reference=w.events(ref), events=w.events(pred))
        if not np.isfinite(y).all() or row["ort_max"] > .005 or (not args.offline and
                (row["sim_max"] > .01 or row["events"] != row["reference"])):
            raise ValueError(row)
        rows.append(row)
    print("frames", sum(r["frames"] for r in rows), "max", max(r["sim_max"] for r in rows),
          "changed", sum(r["changed"] for r in rows), flush=True)
    if args.calibrate:
        calibrate(args.sim, args.calibrate, [w.features((x+bytes(16000))[:2*SAMPLES])[0]
                                          for _, _, x, _, _ in groups["train"]])
    with args.report.open("x") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
