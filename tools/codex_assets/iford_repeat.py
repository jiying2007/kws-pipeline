"""Fit a small first-wo acoustic rescorer using only training voices."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import iford_verify, iford_voices, npu_pair, npu_ptq

XIAO, WO = 1462, 2093


def collect(np, scores):
    ids = scores.argmax(1)
    x = [i for i,t in enumerate(ids) if t == XIAO and (not i or ids[i-1] != t)]
    if len(x) != 2 or not 7 <= x[1]-x[0] <= 24 or WO not in ids[x[1]+2:]:
        return None
    section = scores[x[0]+2:x[1]-1]
    # Compare the most likely interior wo with blank and other speech separately.
    wo = section[:,WO]
    gap = wo - np.delete(section, [0,WO], axis=1).max(1)
    blank = wo - section[:,0]
    best = int(np.argmax(np.minimum(gap, blank)))
    return [float(np.clip(v,-12,12)) for v in (gap[best], blank[best], gap.max())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("package","lib","graph"):
        p.add_argument("--"+opt, type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    if not args.dry_run and (not args.output or args.output.exists()):
        p.error("need a fresh output directory")
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    groups,_ = npu_pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    rows = iford_voices.rows(groups, True)
    window = iford_verify.Window(args.package,args.lib)
    net = npu_ptq.session(npu_pair.bound(args.graph,iford_voices.HAO4))
    inputs,labels,hashes = [],[],[]
    for meta,_,pcm,label,_ in rows:
        if label!=2 and "_replace_" not in meta["name"]:
            continue
        x = torch.frombuffer(bytearray(pcm),dtype=torch.int16).float()
        active = (x.abs()>.06*x.abs().max()).nonzero().flatten()
        a,b = int(active[0]),int(active[-1])
        for dip in (0,.65,.90,.97):
            # Apply the same first-vowel dip to target and substitution clips.
            y=x.clone()
            left,right=a+(b-a)//5,a+(b-a)//2
            y[left:right]*=1-dip*torch.hann_window(right-left,periodic=False)
            audio=y.round().short().numpy().tobytes()+bytes(16000)
            v,n=window.features(audio[-77280:])
            scores=net.run(None, {"features":v.transpose(0,3,1,2)})[0][0,:,0,:n].T
            feat=collect(np,scores)
            if feat is not None:
                inputs.append(feat)
                labels.append(int(label==2))
                hashes.append(npu_pair.sha(audio))
    x=torch.tensor(inputs)
    y=torch.tensor(labels)
    if not torch.isfinite(x).all() or min(labels.count(0),labels.count(1))<10:
        raise ValueError("insufficient supported training sequences")
    w=torch.zeros(4,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.03)
    for _ in range(300):
        logits=x@w[:3]+w[3]
        loss=F.softplus((1-2*y)*logits)
        cost=loss[y==1].mean()+loss[y==0].mean()+.02*w[:3].square().sum()
        opt.zero_grad()
        cost.backward()
        opt.step()
        with torch.no_grad():
            w[:3].clamp_(min=0)
    w=w.detach()
    z=x@w[:3]+w[3]
    print("train",y.bincount().tolist(),"coeff",w.tolist(),"scores",
          [z[y==i].quantile(torch.tensor([.1,.5,.9])).tolist() for i in (0,1)])
    if args.dry_run:
        return
    args.output.mkdir(parents=True)
    report=dict(split="train",catalog=npu_pair.CATALOG,teacher=iford_voices.HAO4,
                hashes=hashes,counts=y.bincount().tolist(),weights=w.tolist(),
                source=npu_pair.sha(Path(__file__).read_bytes()),lib=npu_pair.sha(args.lib.read_bytes()))
    (args.output/"repeat.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    values=",".join(float(v).hex()+"f" for v in w)
    (args.output/"repeat_weights.h").write_text("static const float repeat_weights[4]={"+values+"};\n")


if __name__=="__main__":
    main()
