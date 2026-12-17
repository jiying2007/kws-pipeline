"""Offline only. Probe the window FSMN every 320 ms independently of proposals."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_chain56 import NAMES, REF, fetch, verifier, secondary, predict
from tools.codex_assets.iford_mine56 import heads, HEAD


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--part",type=int,choices=range(4),required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    verify = verifier(args.package,"s02",detailed=True)
    model = heads()["secondary"]
    for suite in ("repeat","playback","speech","transfer","mixed"):
        for name,raw,_,_ in fetch(suite):
            with np.load(REF/f"{name}-0.npz") as d:
                info = json.loads(str(d["info"]))
            if name not in NAMES or sha256(raw).hexdigest()!=info["pcm"] or len(raw)%1280:
                raise ValueError("unrecognized input")
            dest = args.root/f"scans-{name}-{args.part}.json"
            if args.dry_run:
                continue
            if dest.exists():
                raise FileExistsError(dest)
            scores = {}
            for b in range(7+8*args.part,len(raw)//1280,32):
                if str(b) in info["scores"]:
                    scores[b] = info["scores"][str(b)]
                    continue
                stop = 1280*(b+1)
                logits,ids,v = verify(raw[max(0,stop-77280):stop],0)
                hard = [float(v[-20:][ids[-20:]==k].max(initial=0)) for k in (1,2)]
                scores[b] = [hard,predict(model,secondary(logits)).tolist()]
            with dest.open("x") as f:
                json.dump(dict(pcm=info["pcm"],head=HEAD,scores=scores),f,allow_nan=False)
            print(name,len(scores),flush=True)


if __name__=="__main__":
    main()
