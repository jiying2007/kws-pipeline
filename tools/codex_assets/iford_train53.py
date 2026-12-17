"""Dual-encoder transfer and event-level phase consistency on training clips only."""
import argparse
import json
from pathlib import Path
from tools.codex_assets.iford_adapt52 import HEADS, BUILD, inc, read, torch
from tools.codex_assets.iford_paired50 import tp, forward, F


def peak_pair(views, k, start):
    if k not in (1,2) or len(views)!=2 or views[0][2]!=0 or views[1][2] not in range(640,4800,640):
        raise ValueError("incorrect phase pair")
    locations = []
    for x,y,_ in views:
        ids = torch.where(y==k)[0]+start
        if len(ids) not in (1,2) or len(x)!=len(y):
            raise ValueError("invalid endpoint span")
        locations.append([int(ids[0]),int(ids[-1])])
        start += len(y)
    return locations


def dataset(root):
    xs,ys,teacher,pairs = [],[],[],[]
    offset = 0
    hashes = []
    for shard in range(4):
        src = BUILD/f"iford-gate52/part{shard}.pt"
        file = root/f"pairs{shard}.pt"
        part = torch.load(file,weights_only=True,map_location="cpu")
        prior = torch.load(src,weights_only=True,map_location="cpu")["rows"]
        if (part["source"]!=inc.sha256(src.read_bytes()).hexdigest() or
                part["image"]!=inc.L5_DIGEST or len(prior)!=len(part["rows"])):
            raise ValueError("training source mismatch")
        hashes.append(inc.sha256(file.read_bytes()).hexdigest())
        for (i,m,k,views),(idx,_,mode,x0,y0) in zip(part["rows"],prior):
            if (i,m,k)!=(idx,mode,int(y0.max())) or not torch.equal(views[0][1],y0):
                raise ValueError("unaligned targets")
            if k:
                pairs.append(peak_pair(views,k,offset))
            for x,y,extra in views:
                if x.shape!=(len(y),6,136) or not torch.isfinite(x).all():
                    raise ValueError("bad embeddings")
                xs.append(x)
                ys.append(y)
                # Only the original phase has a frame-aligned Gate51 teacher.
                teacher.append(x if extra else x0)
                offset += len(y)
    return torch.cat(xs),torch.cat(ys),torch.cat(teacher),torch.tensor(pairs),hashes


def train(data, seed, paired, bank=False):
    torch.manual_seed(seed)
    x,y,alt,pairs,_ = data
    parent = read(HEADS[2])
    mean,std,*params = [torch.tensor(w) for w in parent["weights"]]
    def normalize(a):
        return ((a-mean)/std).clamp(-6,6)
    x = normalize(x)
    net = tp.Temporal()
    layers = [*net.project.parameters(),*net.combine.parameters(),*net.output.parameters()]
    with torch.no_grad():
        for layer,w in zip(layers,params):
            layer.copy_(w)
        old = forward(net,x,False)[0]
        new = forward(net,normalize(alt),False)[0]
        target = (old/2).softmax(1)
        ok = new.argmax(1)==y
        target[ok] = (target[ok]+(new[ok]/2).softmax(1))*.5
    # Retain the original large Chinese teacher's aligned hidden supervision.
    src = BUILD/"iford-gate46/large.pt"
    if inc.sha256(src.read_bytes()).hexdigest()!=parent["provenance"]["data"]:
        raise ValueError("large teacher drift")
    a,labels,hidden,phone,valid = torch.load(src,weights_only=True,map_location="cpu")
    a = normalize(a)
    if bank:
        # Rank training backgrounds only. Holdout recordings never enter the bank.
        src = BUILD/"iford-gate46/s02.pt"
        if inc.sha256(src.read_bytes()).hexdigest()!=read(src.with_name("s02-45.json"))["provenance"]["data"]:
            raise ValueError("S02 training cache drift")
        sim,sy,*_ = torch.load(src,weights_only=True,map_location="cpu")
        with torch.no_grad():
            pool = torch.cat([a[labels==0],normalize(sim[sy==0])])
            def rank(b):
                return forward(net,b,False)[0].softmax(1)[:,1:].amax(1)
            values = torch.cat([rank(b) for b in pool.split(512)])
            difficult = pool[values.topk(1024).indices]
        bank_rng = torch.Generator().manual_seed(seed+530)
    hidden = hidden-hidden[valid].mean(0)
    aux = torch.where(valid & (labels>0))[0]
    neg = torch.where(y==0)[0]
    hard = neg[old[neg].softmax(1)[:,0].topk(384,largest=False).indices]
    words = y[pairs[:,0,0]]
    groups = [torch.where(words==k)[0] for k in (1,2)]
    def sample(ids,n):
        return ids[torch.randint(len(ids),(n,))]
    opt = torch.optim.AdamW([{"params":layers,"lr":.00018},
                             {"params":[*net.hidden.parameters(),*net.phone.parameters()],"lr":.003}],
                            weight_decay=.01)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,160)
    for step in range(160):
        selected = torch.cat([sample(g,24) for g in groups])
        pos = pairs[selected]
        bg = torch.cat([sample(neg,128),sample(hard,64)])
        b = torch.cat([bg,pos.flatten()])
        logits,_ = forward(net,x[b],False)
        loss = F.cross_entropy(logits[:len(bg)],y[bg])
        # Pool only valid endpoints of each view; never align by chunk number.
        logits_pos = logits[len(bg):].reshape(-1,2,2,3)
        k = words[selected]
        logp = logits_pos.log_softmax(-1)
        peak = logp.gather(-1,k[:,None,None,None].expand(-1,2,2,1)).squeeze(-1).amax(-1)
        loss -= .6*peak.mean()
        loss += 2*F.kl_div((logits/2).log_softmax(1),target[b],reduction="batchmean")
        if paired:
            loss += .35*F.smooth_l1_loss(peak[:,0],peak[:,1])
            loss += .25*F.cross_entropy(logits_pos[:,:,:,1:].reshape(-1,2),
                                         (k-1).repeat_interleave(4))
        ids = sample(aux,64)
        _,z = forward(net,a[ids],False)
        loss += .15*(1-F.cosine_similarity(net.hidden(z),hidden[ids]).mean())
        loss -= .2*(phone[ids]*net.phone(z).log_softmax(1)).sum(1).mean()
        if bank:
            hard_bg = difficult[torch.randint(len(difficult),(96,),generator=bank_rng)]
            pred = forward(net,hard_bg,False)[0]
            loss += .35*F.softplus(pred[:,1:].amax(1)-pred[:,0]+1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        decay.step()
    return [w.detach().tolist() for w in (mean,std,*layers)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--bank",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    data = dataset(args.root)
    print("pairs",len(data[3]),"windows",torch.bincount(data[1]+1).tolist(),flush=True)
    if args.dry_run:
        return
    for seed in (45,2346,3407):
        for paired in ((True,) if args.bank else (False,True)):
            key = ("bank" if args.bank else ("joint" if paired else "control"))+f"-{seed}"
            weights = train(data,seed,paired,args.bank)
            with (args.root/f"{key}.json").open("x") as f:
                json.dump(dict(weights=weights,seed=seed,paired=paired,bank=args.bank,inputs=data[-1],
                               teacher=tp.PIN,parent=inc.sha256(HEADS[2].read_bytes()).hexdigest()),
                          f,allow_nan=False)
            print(key,flush=True)


if __name__=="__main__":
    main()
