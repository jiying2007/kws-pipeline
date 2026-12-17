"""Anchored 49B fine tuning with training-only hard negative and weak positive mining."""
import argparse
from pathlib import Path
import json
from tools.codex_assets.iford_paired50 import tp, torch, F, ROOT, forward, prepare


def refine(model, data, seed, scale):
    torch.manual_seed(seed)
    x, y = data[:2]
    mean, std, *weights = [torch.tensor(a) for a in model["weights"]]
    x = ((x-mean)/std).clamp(-6,6)
    net = tp.Temporal()
    layers = [*net.project.parameters(), *net.combine.parameters(), *net.output.parameters()]
    with torch.no_grad():
        for dst, src in zip(layers,weights):
            dst.copy_(src)
        prior = torch.cat([forward(net,b,False)[0] for b in x.split(1024)])
    ids = [torch.where(y==k)[0] for k in range(3)]
    confidence = prior.softmax(1)
    if any(len(a)==0 for a in ids):
        raise ValueError("need background and both words for hard mining")
    hard = [a[confidence[a,k].topk(min(n,len(a)),largest=False).indices]
            for k,(a,n) in enumerate(zip(ids,(512,192,192)))]
    opt = torch.optim.AdamW(layers,lr=.00025,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,120)
    for step in range(120):
        batch = torch.cat([a[torch.randint(len(a),(n,))] for a,n in
                           zip(ids+hard,[128,32,32,64,32,32])])
        noisy = x[batch]+.04*torch.randn_like(x[batch])
        logits, _ = forward(net,noisy,False)
        target = y[batch]
        ce = F.cross_entropy(logits,target,reduction="none")
        loss = ce[:192].mean()+ce[192:256].mean()+scale*ce[256:].mean()
        loss += .2*F.cross_entropy(logits[256:,1:],target[256:]-1)
        loss += 2*F.kl_div((logits/2).log_softmax(1),(prior[batch]/2).softmax(1),reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    return [a.detach().tolist() for a in (mean,std,*layers)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    data, _, _, _, hashes = prepare(a.package)
    parent = ROOT/"iford-gate49/expanded-45.json"
    model = json.loads(parent.read_text())
    if model["inputs"] != hashes:
        raise ValueError("different training inputs")
    if a.dry_run:
        return
    for seed in (45,2346,3407):
        for mode, scale in (("mine",.5),("weak",1.5)):
            weights = refine(model,data,seed,scale)
            with (a.out/f"{mode}-{seed}.json").open("x") as f:
                json.dump(dict(model,weights=weights,seed=seed,mode=mode,
                               parent=tp.sha256(parent.read_bytes()).hexdigest()),f,allow_nan=False)
            print(mode,seed,flush=True)


if __name__ == "__main__":
    main()
