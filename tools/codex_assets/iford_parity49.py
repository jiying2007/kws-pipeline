"""Replay compiled candidate and compare its raw rescues before existing priority rules."""
import argparse
import ctypes
import json
import numpy as np
from pathlib import Path

from tools.codex_assets.iford_compare49 import r, read, soft_path, conditional


def check(lib, trace, model, path_floor, word_floor, *, joint=False):
    with np.load(trace) as d:
        q, h, t = (np.ascontiguousarray(d[k], dtype=dtype) for k, dtype in
                   (("q", "f4"), ("h", "f4"), ("t", "i4")))
        info = json.loads(str(d["info"]))
    if q.shape != (len(t),10,5) or h.shape != (len(t),512):
        raise ValueError("invalid tensor shape")
    size = info["spans"][-1][1]
    windows = np.full((size,4), -1., "f4")
    scores = {int(k):v for k,v in info["scores"].items()}
    for end in info["requests"]:
        windows[end] = np.asarray(scores[end]).reshape(4)
    out = np.zeros((len(t),2), "f4")
    ids = np.zeros(size, "u4")
    lib(len(t),h,q,t,windows,len(ids),out,ids)
    ref = r.temporal.predict(model,q,h)
    error = float(np.max(np.abs(out-ref)))
    np.testing.assert_allclose(out, ref, atol=2e-5)
    confirmed, _ = conditional(t,soft_path(q),info["requests"],set(info["busy"]),
                                scores,path_floor,.50,False)
    supported = r.proposals(t,np.where(soft_path(q)>=.40,ref,0.),.98) if joint else {}
    events = {**supported, **r.proposals(t,ref,word_floor), **confirmed}
    got = {int(i):int(ids[i]) for i in np.flatnonzero(ids)}
    if got != events:
        raise ValueError((trace.name, sorted(set(events.items()) ^ set(got.items()))[:10]))
    return len(t), len(events), error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--joint50",action="store_true",help="49B model and additional gate50 traces next to lib")
    p.add_argument("--dry-run",action="store_true",help="allow incomplete sets for development")
    a = p.parse_args()
    config = ((a.root/"b" if a.joint50 else a.lib.parent) / "config49.h").read_text().splitlines()
    path, word = [float(line.split()[-1].rstrip("f")) for line in config[:2]]
    lib = ctypes.CDLL(str(a.lib.resolve())).replay49
    ptr = lambda kind: np.ctypeslib.ndpointer(dtype=kind, flags="C_CONTIGUOUS")
    lib.argtypes = [ctypes.c_uint,ptr("f4"),ptr("f4"),ptr("i4"),ptr("f4"),
                    ctypes.c_uint,ptr("f4"),ptr("u4")]
    lib.restype = None
    model = read(a.root/"expanded-45.json")
    traces = sorted(a.root.glob("*.npz"))
    if a.joint50:
        traces.extend(sorted(a.lib.parent.glob("*-1.npz")))
        traces.append(a.root/"hold/transfer-3.npz")
    rows = [check(lib,trace,model,path,word,joint=a.joint50) for trace in traces]
    if not rows or (not a.dry_run and len(rows)!=(36 if a.joint50 else 28)):
        raise ValueError("missing traces")
    print("streams/chunks/proposals/max_error",len(rows),sum(x[0] for x in rows),
          sum(x[1] for x in rows),max(x[2] for x in rows))


if __name__ == "__main__":
    main()
