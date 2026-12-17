"""Collect training-only CTC verifier features for the independent repeat scan."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_chain56 import verifier,predict,secondary
from tools.codex_assets.iford_feedback56 import training,timeline
from tools.codex_assets.iford_mine56 import heads,examples,HEAD,INDEX,QDQ


def windows(root, *, extension=False, corpus=None):
    rows,meta = training() if corpus is None else corpus
    for part in (0,1):
        raw,spans = timeline(rows,meta,part)
        for lo,hi,k,_ in spans:
            for back in ((0,4,10) if extension else (2,7)):
                stop = (hi//2-back)*1280
                if stop<=640*lo:
                    raise ValueError("short window")
                yield k,raw[max(0,stop-77280):stop]
    with np.load(root/"mined.npz") as bank:
        if (str(bank["source"]),str(bank["head"]),str(bank["graph"]))!=(INDEX,HEAD,QDQ):
            raise ValueError("invalid mining source")
        groups,score = bank["ids"],bank["y"][:,1]
    ids = set()
    for speaker in range(20):
        candidates = np.flatnonzero(groups==speaker)
        rank = np.argsort(-score[candidates],kind="stable")
        ids.update(candidates[rank[32:64] if extension else rank[:32]])
    if len(ids)!=640:
        raise ValueError("missing hard negatives")
    for i,(speaker,x) in enumerate(examples()):
        if i not in ids:
            continue
        if groups[i]!=speaker:
            raise ValueError("training speaker mismatch")
        pcm = (x.numpy()*32768).round().clip(-32768,32767).astype("<i2").tobytes()
        yield 0,(pcm+bytes(-len(pcm)%1280+4*1280))[-77280:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--part",type=int,choices=range(4),required=True)
    p.add_argument("--extend-from",type=Path,help="use disjoint offsets and next 32 ranked clips per speaker")
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    verify = verifier(args.package,"s02",detailed=True)
    model = heads()["secondary"]
    data = []
    source = args.extend_from or args.root
    for j,(k,raw) in enumerate(windows(source,extension=args.extend_from is not None)):
        if j%4!=args.part or args.dry_run:
            continue
        logits,ids,v = verify(raw,0)
        hard = [float(v[-20:][ids[-20:]==w].max(initial=0)) for w in (1,2)]
        data.append([j,k,sha256(raw).hexdigest(),hard,predict(model,secondary(logits)).tolist()])
    if not args.dry_run:
        with (args.root/f"veto-{args.part}.json").open("x") as f:
            json.dump(data,f,allow_nan=False)


if __name__=="__main__":
    main()
