"""Primary-only PCM phase sensitivity with fixed thresholds and fixed stream length."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_primary46 import r, candidates, replay


def shift(raw, samples):
    if not raw or len(raw)%2 or abs(samples)*2>=len(raw):
        raise ValueError("invalid PCM shift")
    if not samples:
        return raw
    n = abs(samples)*2
    return bytes(n)+raw[:-n] if samples>0 else raw[n:]+bytes(n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    r.torch.set_num_threads(1)
    paths = dict(original=r.GRAPH.with_name("word31.onnx"),phase=a.root/"step.onnx",
                 isolated=a.root/"isolated.onnx")
    nets = {k:r.old.npu_ptq.session(v.read_bytes()) for k,v in paths.items()}
    report = {}
    for suite in ("repeat","mixed"):
        for name, raw, spans, names in r.old.inputs(suite):
            with np.load(r.ROOT/f"build/iford-gate45/{name}.npz") as ref:
                if r.sha256(raw).hexdigest()!=str(ref["pcm"]):
                    raise ValueError("incorrect input split")
            if a.dry_run:
                continue
            report[name] = {}
            for key,net in nets.items():
                hits, rows = [], {}
                for ms in (0,-9,-6,-3,3,6,9):
                    words,_ = r.old.primary(net,shift(raw,16*ms))[:2]
                    events = replay(candidates(words),(50,70))
                    rows[ms] = r.metrics(events,spans,names)
                    trials = r.old.bench.r.split(dict(events=[k for _,k in events],
                        hit_blocks=[i for i,_ in events],confirm_blocks=[]),spans)
                    hits.append({i for i,row in enumerate(trials)
                                 if row["label"]>0 and row["events"]==[row["label"]]})
                stable = set.intersection(*hits)
                changing = set.union(*hits)-stable
                result = dict(stable=len(stable),changing=len(changing),metrics=rows)
                print(name,key,len(stable),len(changing),rows[0],flush=True)
                report[name][key] = result
    if not a.dry_run:
        with (a.root/"offsets.json").open("x") as f:
            json.dump(dict(results=report,models={k:r.sha256(v.read_bytes()).hexdigest()
                                                  for k,v in paths.items()}),f,allow_nan=False)


if __name__=="__main__":
    main()
