"""Causal word contrast and time-aligned training-only teacher supervision."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.codex_assets import iford_incremental43 as inc, iford_teacher as teacher

PIN = "644a6027f0b623d46eaa4d199a3577dc0701d9c3e11df964d50edd2f0f66255b"
STEPS = 6


def features(q, h):
    if q.shape != (len(h),10,5) or h.shape != (len(q),512):
        raise ValueError("bad streaming dimensions")
    if not np.isfinite(q).all() or not np.isfinite(h).all() or (q<0).any() or (q>1).any():
        raise ValueError("bad observation")
    bands = q[:,:,1:].reshape(-1,2,5,4).max(2).reshape(-1,8)
    return np.concatenate((h[:,-128:], np.sqrt(bands)), axis=1).astype(np.float32)


def history(x):
    padded = F.pad(x, (0,0,STEPS-1,0))
    return padded.unfold(0,STEPS,1).transpose(1,2)


def views(wave, k, end, path, rng, preceding=None, *, align_prefix=False, weak=False):
    # Map every acoustic target through the same time warp and leading offset.
    for view in range(8 if k or preceding is not None else 3):
        speed = (1.,.92,1.1,1.18,.85,1.05,.96,1.15)[view]
        delay = int(rng.integers(0,4800))
        gain = (1.,.35,.14,.5,.23,.18,.11,.37)[view]
        x = np.interp(np.arange(0,len(wave),speed),np.arange(len(wave)),wave)*gain
        if view>=3 and (k or preceding is not None):
            center = int(path[(view-3)%4]*320/speed) if k else int(rng.uniform(.2,.8)*len(x))
            width = int(rng.integers(850,1800))
            i = np.arange(max(0,center-width),min(len(x),center+width))
            x[i] *= 1-rng.uniform(.55,.93)*(.5+.5*np.cos(np.pi*(i-center)/width))
        if weak and k and view:
            # Attenuate an entire syllable including adjacent coarticulation.
            pos = (view-1)%4
            center = path[pos]*320/speed
            radius = rng.uniform(1400,3200)
            fade = np.clip((radius-np.abs(np.arange(len(x))-center))/480,0.,1.)
            x *= 1.-rng.uniform(.65,.98)*fade
        if preceding is not None and view!=0:
            gap = int(rng.integers(3200,14400))
            prev = preceding[-24000:]*rng.uniform(.15,1.)
            x = np.concatenate((prev,np.zeros(gap),x))
            delay = len(prev)+gap+(0 if align_prefix else delay)
        x = np.pad(x,(delay if preceding is None or not view else 0,14400))
        if view:
            x[510:] += x[:-510]*.23
            x[1150:] += x[:-1150]*.13
            x += rng.normal(0,rng.uniform(18,110),len(x))
        yield np.rint(x).clip(-32768,32767).astype("<i2").tobytes(),delay,speed,end/speed+delay


def prepare(package, dest, dry, continuous=False, *, aligned=False, l5=None, views_per_row=8,
            weak=False, hidden_teacher=None):
    root = inc.ROOT/"build/iford-teacher32/targets"
    info = json.loads((root/"teachers.json").read_text())
    file = root/"teachers.pt"
    if (info["encoder"] != teacher.ENCODER or info["files"] != teacher.fun.PINS or
            sha256(file.read_bytes()).hexdigest()!=PIN or info["digest"]!=PIN):
        raise ValueError("teacher drift")
    if dry:
        return
    records = torch.load(file,weights_only=True,map_location="cpu")
    if hidden_teacher is not None:
        from tools.codex_assets.iford_teacher46 import DIGEST
        targets = torch.load(hidden_teacher,weights_only=True,map_location="cpu")
        if targets["digest"] != DIGEST or set(targets["hidden"]) != set(records):
            raise ValueError("CTC teacher mismatch")
        for key, value in targets["hidden"].items():
            if value.ndim!=2 or value.size(1)!=320 or not len(value) or not torch.isfinite(value).all():
                raise ValueError("invalid CTC projection")
            records[key]["hidden"] = value
    rows = teacher.word.training_data(torch,package,inc.ROOT/"build/iford-model21/research")
    if [row[-1] for row in rows]!=info["pcm"]:
        raise ValueError("split mismatch")
    w = inc.Window(package,inc.LIB)
    if l5 is not None:
        _,run = inc.runners(w,True,image=l5,digest=inc.L5_DIGEST)
    else:
        run,_ = inc.runners(w,False)
    rng = np.random.default_rng(45)
    negatives = [r[0].numpy()*32768 for r in rows if not r[1]]
    items = []
    for wave,k,end,_,key in rows:
        t = records[key]
        prev = negatives[rng.integers(len(negatives))] if continuous else None
        for index,(pcm,delay,speed,stop) in enumerate(views(
                wave.numpy()*32768,k,end*320,t["path"],rng,prev,align_prefix=aligned,weak=weak)):
            if index >= views_per_row:
                continue
            blocks,q,h = map(np.asarray,zip(*inc.collect(w,run,pcm)))
            x = history(torch.from_numpy(features(q,h)))
            # Ten 30 ms rows per chunk. Teacher uses 40 ms hidden, 30 ms posteriors.
            centers = (np.arange(len(x)*10)*480-delay)*speed
            center = torch.from_numpy(centers).reshape(-1,10)
            valid = (center>=0)&(center<len(wave))
            def pool(key, stride):
                a = t[key]
                z = a[(center/stride).round().long().clamp(0,len(a)-1)]
                return (z*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
            delta = (np.arange(len(x))*4800+5040)-stop
            y = torch.zeros(len(x),dtype=torch.long)
            if k:
                y[(delta>=-640)&(delta<7300)] = k
                y[(delta>=-8400)&(delta< -640)] = -1
                y[(delta>=7300)&(delta<10500)] = -1
            items.append((x,y,pool("hidden",640),pool("soft",480),valid.any(1)))
    tensors = tuple(torch.cat(z) for z in zip(*items))
    print(len(rows),len(items),torch.bincount(tensors[1]+1).tolist(),flush=True)
    with dest.open("xb") as f:
        torch.save(tensors,f)


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(136,24)
        self.combine = nn.Linear(24*STEPS,32)
        self.output = nn.Linear(32,3)
        self.hidden = nn.Linear(24,320)
        self.phone = nn.Linear(24,6)

    def forward(self,x):
        z = self.project(x).relu()
        y = self.combine(z.flatten(1)).relu()
        return self.output(y),self.hidden(z[:,-1]),self.phone(z[:,-1])


def train(data, seed, distill, dest, mask=0., *, provenance=None, weak_context=False):
    torch.manual_seed(seed)
    x,y,hidden,soft,valid = torch.load(data,map_location="cpu",weights_only=True)
    mean = x[:,-1].mean(0)
    std = x[:,-1].std(0).clamp_min(.06)
    x = ((x-mean)/std).clamp(-6,6)
    hidden = hidden-hidden[valid].mean(0)
    ids = [torch.where(y==k)[0] for k in range(3)]
    net = Temporal()
    opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.04)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,500)
    for i in range(500):
        b = torch.cat([a[torch.randint(len(a),(n,))] for a,n in zip(ids,(256,48,48))])
        batch = x[b]+.055*torch.randn_like(x[b])
        if weak_context:
            # Simulate one unreliable 150 ms band and an attenuated embedding.
            # Apply the same corruption to background and positive windows.
            sample = torch.arange(len(b))
            time = torch.randint(1,6,(len(b),))
            band = 128+4*torch.randint(2,(len(b),1))+torch.arange(4)
            batch[sample[:,None],time[:,None],band] *= .12
            batch[sample,time,:128] *= .55
        if mask:
            batch[:,:,:128] *= (torch.rand(len(b),1,1)>=mask)
        logits,z,p = net(batch)
        loss = F.cross_entropy(logits,y[b])
        loss += .45*F.cross_entropy(logits[256:,1:],y[b][256:]-1)
        if weak_context:
            positive = F.cross_entropy(logits[256:],y[b][256:],reduction="none")
            loss += .15*positive.reshape(2,48).topk(12).values.mean()
        hard = F.cross_entropy(logits[:256],y[b][:256],reduction="none").topk(32).values
        loss += .35*hard.mean()
        if distill:
            v = valid[b]
            loss += .22*(1-F.cosine_similarity(z[v],hidden[b][v]).mean())
            loss -= .35*(soft[b][v]*p[v].log_softmax(1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
    if mask==1.:
        with torch.no_grad():
            net.project.weight[:,:128].zero_()
    layers = [mean,std,*net.project.parameters(),*net.combine.parameters(),*net.output.parameters()]
    with dest.open("x") as f:
        metadata = dict(provenance=provenance) if provenance else {}
        json.dump(dict(seed=seed,distill=distill,mask=mask,teacher=PIN,weights=[a.detach().tolist() for a in layers],**metadata),f,allow_nan=False)


def predict(model, q, h):
    mean,std,w,b,u,c,v,d = [torch.tensor(a,dtype=torch.float32) for a in model["weights"]]
    x = history(torch.from_numpy(features(q,h)))
    z = F.linear(((x-mean)/std).clamp(-6,6),w,b).relu()
    a = F.linear(z.flatten(1),u,c).relu()
    return F.linear(a,v,d).softmax(1).numpy()[:,1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--reuse",action="store_true")
    ap.add_argument("--continuous",action="store_true")
    ap.add_argument("--mask",type=float,choices=(0.,.5,1.),default=0.)
    ap.add_argument("--models",type=Path)
    a=ap.parse_args()
    torch.set_num_threads(1)
    data=a.out/"train.pt"
    if not a.reuse or a.dry_run:
        prepare(a.package,data,a.dry_run,a.continuous)
    if not a.dry_run:
        for name,seed,kd in (("control",45,False),("joint",45,True),("seed2",2346,True),("seed3",3407,True)):
            train(data,seed,kd,(a.models or a.out)/(name+".json"),a.mask)
            print(name,flush=True)


if __name__=="__main__":
    main()
