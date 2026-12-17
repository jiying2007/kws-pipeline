"""Adapt the existing 32x16x2 candidate head to measured S02 word/phone outputs."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.codex_assets.iford_feedback56 import training,timeline,IMAGES,features,BUILD
from tools.codex_assets.iford_mine56 import INDEX,HEAD,QDQ,pinned,heads,primary_features,predict
from tools.codex_assets.iford_eval55 import r,run
from tools.codex_assets.iford_heads41 import header

META = "ac06de18cbf01b19448e4638ac9637858843cf97cd6465878f3194ec51439434"


def hard_bank(root):
    with np.load(root/"mined.npz") as mined:
        if (str(mined["head"]),str(mined["source"]),str(mined["graph"]))!=(HEAD,INDEX,QDQ):
            raise ValueError("unbound negative bank")
        groups,x,y = (mined[key] for key in ("ids","x","y"))
    if (x.shape!=(9337,2,32) or y.shape!=(9337,2) or groups.shape!=(9337,) or
            set(groups)!=set(range(20)) or not np.isfinite(x).all()):
        raise ValueError("incomplete negative bank")
    scores = predict(heads()["primary"],x.reshape(-1,32)).reshape(-1,2,2)
    np.testing.assert_allclose(scores.diagonal(axis1=1,axis2=2),y,atol=1e-5,rtol=1e-4)
    hard = []
    for speaker in range(20):
        ids = np.flatnonzero(groups==speaker)
        for k in range(2):
            chosen = ids[np.argsort(-y[ids,k],kind="stable")[:32]]
            hard.append(x[chosen,k])
    return torch.from_numpy(np.concatenate(hard))


def supervision(spans,meta,teacher):
    table = {a["pcm"]:a for a in meta["alignment"]}
    n = spans[-1][1]
    labels = torch.zeros(n,dtype=torch.long)
    target = torch.zeros(n,330)
    for lo,hi,k,key in spans:
        if k:
            info = table[key]
            if info["label"]!=k or not 3<=info["end"]<hi-lo-8:
                raise ValueError("incorrect word endpoint")
            stop = lo+info["end"]
            labels[max(lo,stop-16):min(hi,stop+15)] = -1
            labels[stop-3:stop+9] = k
        data = teacher[key]
        time = torch.arange(hi-lo-16)
        dst = target[lo:hi-16]
        dst[:,:320] = data["hidden"][(time//2).clamp_max(len(data["hidden"])-1)]
        dst[:,320:326] = data["soft"][(time*2/3).round().long().clamp_max(len(data["soft"])-1)]
        if k and min(info["confidence"])>=.005:
            for j,at in enumerate(info["path"]):
                dst[:,326+j] = torch.exp(-.5*((time-at)/1.25)**2)
    # The first pair ends on frame one. Never align two different streams across a join.
    return labels[1:],target[1:]


def inputs(root,mode):
    rows,meta = training()
    teacher_root = BUILD/"iford-teacher32/targets"
    pinned(teacher_root/"teachers.json",META)
    teacher = torch.load(teacher_root/"teachers.pt",map_location="cpu",weights_only=True)
    if mode=="control":
        net = r.old.npu_ptq.session(pinned(BUILD/"iford-gate55/dual/word31.qdq.onnx",QDQ))
    xs,ys,targets = [],[],[]
    for part in range(2):
        raw,spans = timeline(rows,meta,part)
        if mode=="control":
            features_in = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768)
            z = run(net,features_in.numpy())
        else:
            with np.load(root/f"training-{part}.npz") as src:
                if (str(src["pcm"])!=sha256(raw).hexdigest() or str(src["image"])!=IMAGES["dual"][1]
                    or str(src["teacher"])!=meta["digest"] or
                    json.loads(str(src["spans"]))!=[list(v) for v in spans]):
                    raise ValueError("training timeline changed")
                z = torch.from_numpy(src["z"])
        if z.shape!=(len(raw)//640,11) or not torch.isfinite(z).all():
            raise ValueError("invalid training feedback")
        xs.append(torch.from_numpy(primary_features(z[:,:9])[2]).float())
        label,aux = supervision(spans,meta,teacher)
        ys.append(label)
        targets.append(aux)
    return torch.cat(xs),torch.cat(ys),torch.cat(targets),hard_bank(root)


def optimize(x,y,targets,bank,use_teacher):
    mean,std,w,b,u,c = [torch.tensor(v,dtype=torch.float32) for v in heads()["primary"]]
    norm = lambda t: ((t-mean)/std).clamp(-6,6)
    x,bank = norm(x),norm(bank)
    model = nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2))
    projection = nn.Linear(16,330)
    with torch.no_grad():
        for dst,src in zip(model.parameters(),(w,b,u,c)):
            dst.copy_(src)
        prior = model(x).sigmoid()
    groups = [torch.where(y==k)[0] for k in range(3)]
    if min(map(len,groups))==0:
        raise ValueError("empty class")
    neg = groups[0]
    hard = neg[prior[neg].amax(1).topk(512).indices]
    valid = torch.where(targets[:,320:326].sum(1)>.9)[0]
    targets[:,:320] -= targets[valid,:320].mean(0)
    params = list(model.parameters())+list(projection.parameters())
    opt = torch.optim.AdamW([dict(params=model.parameters(),lr=.001),
                             dict(params=projection.parameters(),lr=.005)],weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,120)

    def sample(ids,n):
        return ids[torch.randint(len(ids),(n,))]

    for step in range(120):
        ids = torch.cat([sample(groups[1],64),sample(groups[2],64),sample(neg,256),sample(hard,64)])
        truth = (y[ids,None]==torch.tensor([1,2])).float()
        logits = model(x[ids])
        p = logits.sigmoid()
        loss = F.binary_cross_entropy_with_logits(logits,truth,pos_weight=torch.tensor([3.,3.]))
        loss += .4*F.softplus(model(bank)).mean()
        # Penalize newly strong background scores and regression on known word frames.
        drift = (p-prior[ids])*(1-2*truth)
        loss += 2*F.relu(drift).mean()+.5*F.mse_loss(p,prior[ids])
        aligned = sample(valid,256)
        if use_teacher:
            embedding = model[:2](x[aligned])
            aux = projection(embedding)
            label = targets[aligned]
            loss += .15*(1-F.cosine_similarity(aux[:,:320],label[:,:320]).mean())
            loss -= .25*(label[:,320:326]*aux[:,320:326].log_softmax(1)).sum(1).mean()
            loss += .2*F.binary_cross_entropy_with_logits(aux[:,326:],label[:,326:],
                                                           pos_weight=torch.full((4,),15.))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
    return [a.detach().tolist() for a in (mean,std,*model.parameters())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--mode",choices=("control","feedback","teacher"),required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(56)
    torch.use_deterministic_algorithms(True)
    x,y,aux,bank = inputs(args.root,args.mode)
    if args.dry_run:
        return
    state = heads()
    state["primary"] = optimize(x,y,aux,bank,args.mode=="teacher")
    files = ["mined.npz"]+([] if args.mode=="control" else ["training-0.npz","training-1.npz"])
    sources = {n:sha256((args.root/n).read_bytes()).hexdigest() for n in files}
    sources.update(mode=args.mode,teacher=META,base=HEAD,graph=QDQ if args.mode=="control" else IMAGES["dual"][1])
    state.update(graph=sources["graph"],provenance=sources,frames=len(y),hard=len(bank),
                 sources=sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest())
    generated = header(state)
    out = args.root/args.mode
    out.mkdir()
    with (out/"heads.json").open("x") as f:
        json.dump(state,f,allow_nan=False)
    with (out/"heads41_weights.h").open("x") as f:
        f.write(generated)
    print(args.mode,len(y),torch.bincount(y+1).tolist(),len(bank))


if __name__=="__main__":
    main()
