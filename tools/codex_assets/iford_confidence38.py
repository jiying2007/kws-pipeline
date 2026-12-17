"""Fit a causal word/phone rescue gate on training sources only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.codex_assets.iford_joint37 import bench,npu_ptq


def evidence(words,phones):
    import numpy as np
    paths = bench.ordered_scores(phones)
    prob = words[:,1:]
    pair = np.minimum(prob[1:],prob[:-1])
    history = np.lib.stride_tricks.sliding_window_view(np.pad(prob,((4,0),(0,0))),6,axis=0)
    return np.stack((pair,history.mean(-1),paths[1:],np.sqrt(pair*paths[1:]),
                     pair[:,::-1],paths[1:,::-1]),axis=-1)


def scores(values,gate):
    import numpy as np
    weights = np.array(gate["weights"])
    if weights.shape!=(2,7) or not np.isfinite(weights).all():
        raise ValueError("invalid gate")
    return (values*weights[:,:6]).sum(-1)+weights[:,6]


def train(x,y):
    import torch
    import torch.nn.functional as F
    weights = torch.zeros(2,7,requires_grad=True)
    opt = torch.optim.LBFGS([weights],max_iter=100,line_search_fn="strong_wolfe")
    if not (y.any(0)&(~y).any(0)).all():
        raise ValueError("missing class")
    def closure():
        opt.zero_grad()
        logits = (x*weights[:,:6]).sum(-1)+weights[:,6]
        loss = .002*weights[:,:6].square().sum()
        for k in range(2):
            loss = loss+F.softplus(-logits[y[:,k],k]).mean()
            neg = F.softplus(logits[~y[:,k],k])
            loss = loss+.5*neg.mean()+.5*neg.topk(min(len(neg),500)).values.mean()
        loss.backward()
        return loss
    opt.step(closure)
    return weights.detach().tolist()


def header(gate):
    import math
    if gate["graph"]!="b0957ad2981d6371d090438734137b25baedabcd751f14495bd208323db928b3":
        raise ValueError("gate38 requires the recalibrated word35 graph")
    w = gate["weights"]
    if len(w)!=2 or any(len(r)!=7 or not all(map(math.isfinite,r)) for r in w):
        raise ValueError("invalid gate")
    values = ["    {"+",".join(float(v).hex()+"f" for v in row)+"}" for row in w]
    return ("/* Generated from word35 training data. */\n#pragma once\n"
            "#define GATE38_LOGIT "+math.log(.44/.56).hex()+"f\n"
            "static const float gate38_weights[2][7]={\n"+",\n".join(values)+"\n};\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--header",type=Path,help="export the word35 gate for the shared worker")
    a = p.parse_args()
    if a.output.exists() or (a.header and a.header.exists()):
        p.error("fresh output required")
    import numpy as np
    import torch
    from frontend import features
    from tools.codex_assets import npu_pair,iford_voices
    torch.set_num_threads(1)
    graph = a.model.read_bytes()
    engine = npu_ptq.session(graph)
    groups,_ = npu_pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    rows = groups["train"]+iford_voices.rows(groups,True)
    if a.dry_run:
        return
    xs,ys = [],[]
    rng = torch.Generator().manual_seed(3801)
    sources = sha256()
    for _,_,raw,k,_ in rows:
        sources.update(sha256(raw).digest())
        signal = torch.frombuffer(bytearray(raw),dtype=torch.int16).float()/32768
        active = (signal.abs()>.08*signal.abs().max()).nonzero()
        if not len(active):
            continue
        end = int(active[-1])//320
        for db in (None,12,20):
            x = signal
            if db:
                noise = torch.randn(x.shape,generator=rng)
                noise = torch.nn.functional.avg_pool1d(noise[None,None],7,1,3).flatten()
                x = (x+noise*(x.norm()/noise.norm()/10**(db/20))).clamp(-1,1)
            frames = features(torch.nn.functional.pad(x,(80,6400+(-len(x))%640))).numpy()
            h = np.zeros(engine.get_inputs()[1].shape,np.float32)
            z = []
            for i in range(0,len(frames),2):
                out,h = engine.run(None,dict(features=frames[i:i+2].T[None,:,None,:],history=h))
                z.append(out[0,:,0].T)
            v = torch.from_numpy(np.concatenate(z))
            e = evidence(v[:,:3].softmax(1).numpy(),v[:,3:].softmax(1).numpy())
            idx = np.arange(1,len(v))
            labels = np.zeros((len(e),2),bool)
            if k:
                labels[:,k-1] = (idx>=end-3)&(idx<=end+8)
            keep = labels.any(1)|(e[:,:,0].max(1)>.02)
            if k:
                keep &= labels.any(1)|(idx<end-15)
            xs.append(e[keep])
            ys.append(labels[keep])
    x = torch.tensor(np.concatenate(xs),dtype=torch.float32)
    y = torch.tensor(np.concatenate(ys))
    result = dict(weights=train(x,y),graph=sha256(graph).hexdigest(),sources=sources.hexdigest(),
                  clips=len(rows),frames=len(x),positives=y.sum(0).tolist())
    print(result)
    if a.header:
        with a.header.open("x") as f:
            f.write(header(result))
    with a.output.open("x") as f:
        json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
