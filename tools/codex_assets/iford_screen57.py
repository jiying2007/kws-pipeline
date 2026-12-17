"""Measure primary pairs at fixed 50/70 across frozen development streams."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_chain56 import REF,r,read,features,fetch,primary
from tools.codex_assets.iford_eval55 import run
from tools.codex_assets.iford_report56 import compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--variant",required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.root/args.variant
    graphs = [r.GRAPH.with_name("word31.onnx"),r.GRAPH] if args.variant=="old" else [
        root/"word31.onnx",root/"word31.qdq.onnx"]
    if args.variant!="old":
        meta = read(root/"qdq.json")
        if any(sha256(g.read_bytes()).hexdigest()!=meta[k] for g,k in zip(graphs,("graph","model"))):
            raise ValueError("graph drift")
    nets = [r.old.npu_ptq.session(g.read_bytes()) for g in graphs]
    if args.dry_run:
        return
    results = {}
    for suite in ("repeat","playback","speech","mixed","transfer"):
        for name,raw,spans,names in fetch(suite):
            with np.load(REF/f"{name}-0.npz") as d:
                info = json.loads(str(d["info"]))
            if (sha256(raw).hexdigest()!=info["pcm"] or list(names)!=info["names"] or
                    [list(s) for s in spans]!=info["spans"]):
                raise ValueError("stream mismatch")
            x = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768)
            row = {}
            for phase,net in zip(("float","qdq"),nets):
                z = run(net,x.numpy())
                row[phase] = primary(z.numpy(),spans,names)
            row["quantization"] = compare(row["float"],row["qdq"],spans)
            results[name] = row
    for key in ("float","qdq"):
        print(key,np.sum([v[key]["metrics"] for v in results.values()],axis=0))
    with (args.root/f"screen-{args.variant}.json").open("x") as f:
        json.dump(results,f,allow_nan=False)


if __name__=="__main__":
    main()
