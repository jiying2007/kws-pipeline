"""Test the C runner with a host IFORD callback. Never report stub timing as hardware."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_board as board, npu_iford


def check(args):
    import numpy as np
    ref = json.loads(args.reference.read_bytes())
    stream = args.input.read_bytes()
    if (ref["source"] != "offline" or ref["input"] != board.sha(stream)
            or ref["model"] != board.sha(args.model.read_bytes())
            or len(stream) != 8 + 260*ref["blocks"]):
        raise ValueError("reference identity")
    if args.dry_run:
        return
    import calibrator_custom as sdk
    sdk.set_soc_version("iford")
    sim = sdk.offline_simulator(str(args.model.resolve()), input_config=str(npu_iford.CONFIG),
                                show_log=False)
    pointer = ct.POINTER(ct.c_float)
    callback = ct.CFUNCTYPE(ct.c_int, pointer, pointer, pointer, pointer)
    view = np.ctypeslib.as_array

    @callback
    def invoke(features, history, scores, state):
        try:
            sim.set_input(0, view(features, (1, 1, 2, 32)).copy())
            sim.set_input(1, view(history, (1, 1, 254, 64)).copy())
            sim.invoke()
            np.copyto(view(scores, (1, 1, 2, 5)), sim.get_output(0))
            np.copyto(view(state, (1, 1, 254, 64)), sim.get_output(1))
            return 0
        except Exception as exc:
            print(exc, file=sys.stderr)
            return 1

    run = ct.CDLL(str(args.stub.resolve())).host_replay
    run.argtypes = [callback, ct.c_char_p, ct.c_char_p]
    run.restype = ct.c_int
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)/"host.bin"
        if run(invoke, bytes(args.input), bytes(dst)):
            raise RuntimeError("host replay failed")
        raw = dst.read_bytes()
        logits = b"".join(raw[i+32:i+board.RECORD.size]
                          for i in range(0, len(raw), board.RECORD.size))
        if len(raw) != ref["blocks"]*board.RECORD.size or board.sha(logits) != ref["logits"]:
            raise ValueError("C feedback differs from Python")
        result = dict(source="host-stub-S02", board_tested=False, blocks=ref["blocks"],
                      model=ref["model"], input=ref["input"], logits=ref["logits"],
                      stub=board.sha(args.stub.read_bytes()), tool=board.sha(Path(__file__).read_bytes()))
        with args.report.open("x") as f:
            json.dump(result, f, indent=2)
        print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("input", "model", "reference", "stub", "report"):
        p.add_argument("--"+option, type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    check(p.parse_args())
