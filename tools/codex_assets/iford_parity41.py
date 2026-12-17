"""Validate the C branch schedule and CTC posteriors against research replay."""
import argparse
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_eval41 import primary, secondary, streams, npu_ptq


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("lib","model","report","heads"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--suite",required=True,choices=("mixed","repeat","speech","playback","transfer"))
    ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--run",default="all",help="replay decision variant to audit")
    a = ap.parse_args()
    torch.set_num_threads(1)
    lib = c.CDLL(str(a.lib.resolve()))
    ptr = np.ctypeslib.ndpointer
    fp = ptr(np.float32,flags="C_CONTIGUOUS")
    up = ptr(np.uint32,flags="C_CONTIGUOUS")
    lib.posterior41.argtypes = [fp,c.c_uint,fp]
    lib.trace41.argtypes = [fp,c.c_uint,up,up,up,up,fp]
    lib.trace41.restype = None
    report = json.loads(a.report.read_text())
    heads = json.loads(a.heads.read_text())
    if report["heads"]!=sha256(a.heads.read_bytes()).hexdigest():
        raise ValueError("different heads")
    graph = a.model.read_bytes()
    if heads["graph"]!=sha256(graph).hexdigest():
        raise ValueError("different model")
    if a.dry_run:
        return
    from tools.codex_assets.iford_heads41 import predict
    rng = np.random.default_rng(41)
    for n in (4,20,79,80):
        for ids in ([1027,1401,1462,2093],[1462,2093,1462,2093]):
            logits = rng.normal(size=(n,2601)).astype(np.float32)
            logits[:,0] += 12
            logits[np.arange(n-4,n),ids] += 14
            values = np.empty(2,np.float32)
            if lib.posterior41(logits,n,values):
                raise ValueError("C scoring failed")
            np.testing.assert_allclose(values,predict(heads["secondary"],secondary(logits)),atol=2e-5)
    net = npu_ptq.session(graph)
    for name,raw,_,_ in streams(a.suite,None):
        row = report["results"][name]
        if row["pcm"]!=sha256(raw).hexdigest():
            raise ValueError("PCM mismatch")
        run = row["runs"][a.run]
        n = len(raw)//1280
        levels = np.abs(np.frombuffer(raw,"<i2").astype(np.int32)[:n*640].reshape(n,640)).mean(1).astype(np.uint32)
        masks,sources,accepted = np.zeros((3,n),np.uint32)
        peaks = np.zeros(n,np.float32)
        for t,w in run["events"]:
            if [t,w] not in [e[:2] for e in run["extra"]]:
                accepted[t]=w
        z = np.ascontiguousarray(primary(net,raw,return_logits=True)[-1])
        lib.trace41(z,n,levels,accepted,masks,sources,peaks)
        scheduled = np.flatnonzero(masks)
        actual = [[i,masks[i]] for i in scheduled if sources[i]!=2]
        checks = [i for i in scheduled if sources[i] or peaks[i]<(.5,.7)[masks[i]-1]]
        if actual!=run["candidates"] or checks!=run["requests"]:
            diff = set(checks)^set(run["requests"])
            raise ValueError(f"{name}: C {len(actual)}/{len(checks)}, replay "
                             f"{len(run['candidates'])}/{run['checks']}, differing checks {sorted(diff)[:10]}")
        print(name,n,len(actual),len(checks))


if __name__=="__main__":
    main()
