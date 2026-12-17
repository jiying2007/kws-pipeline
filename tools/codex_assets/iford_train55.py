"""Independent wake-word scores with shared streaming encoder and hard pair negatives."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tools.codex_assets import iford_factorial as data
from tools.codex_assets.iford_word_ipu import lower
from tools.codex_assets.iford_word_replay import cached

BUILD = data.ROOT/"build"


def independent(z,k):
    if k not in (1,2) or z.shape[1]!=11:
        raise ValueError("wrong independent head")
    return z[:,[0,9,2] if k==1 else [0,1,10]]


def hard_pairs(score,negative):
    valid = negative[:,1:] & negative[:,:-1]
    pair = torch.minimum(score[:,1:],score[:,:-1])[valid]
    if not pair.numel():
        return score.sum()*0
    return F.softplus(pair.topk(min(32,len(pair))).values+1.).mean()


def preserve_pairs(score,reference,negative,positive):
    """Penalize upward drift on training speech and downward drift on known hits."""
    def pairs(v):
        return torch.minimum(v[:,1:],v[:,:-1])
    p = pairs(score.sigmoid())
    q = pairs(reference.sigmoid())
    background = negative[:,1:] & negative[:,:-1]
    hits = positive[:,1:] & positive[:,:-1] & (q>.5)
    drift = torch.where(background,p-q,torch.where(hits,q-p,0.))
    return F.relu(drift).topk(min(4,drift.shape[1]),dim=1).values.mean()


def init():
    base = data.backbone(torch,"mixed",64).eval()
    base.load_state_dict(torch.load(BUILD/"iford-cascade35/stream1212/word.pt",weights_only=True))
    if lower(torch,base)!=(BUILD/"iford-cascade35/continuous/word31.onnx").read_bytes():
        raise ValueError("wrong reference")
    from copy import deepcopy
    model = deepcopy(base)
    model.phones = nn.Conv1d(64,8,1)
    with torch.no_grad():
        for dst,src,words in zip(model.phones.parameters(),base.phones.parameters(),base.words.parameters()):
            dst[:6].copy_(src)
            dst[6:].copy_(words[1:])
    return model,base.requires_grad_(False)


def train(args,stream,mentor,length,selection):
    model,base = init()
    model.train()
    model.words.requires_grad_(False)
    trunk = [*model.stem.parameters(),*model.blocks.parameters()]
    if args.frozen:
        for w in trunk:
            w.requires_grad_(False)
    opt = torch.optim.AdamW([dict(params=trunk,lr=.000012),dict(params=model.phones.parameters(),lr=.0004)])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps)
    losses = []
    for step in range(args.steps):
        if step==args.steps//2:
            restore = data.fake_quantize(torch,model)
        xs,ys,targets,neg,_ = zip(*(stream() for _ in range(12)))
        mined = mentor.sample(length)
        x = torch.cat((torch.stack(xs),mined))
        y = F.pad(torch.stack(ys),(0,0,0,len(mined)))
        negative = F.pad(torch.stack(neg),(0,0,0,len(mined)),value=True) & (y==0)
        teacher = base(x)
        z = model(x)
        phone = torch.stack(targets)
        loss = -.2*(phone*z[:len(xs),3:9].log_softmax(1).transpose(1,2)).sum(-1).mean()
        loss += .2*F.smooth_l1_loss(z[:,:9],teacher)
        for k in (1,2):
            a = independent(z,k)
            score = a[:,k]-torch.logsumexp(a[:,[0,3-k]],dim=1)
            loss += .20*F.binary_cross_entropy_with_logits(score,(y==k).float(),pos_weight=x.new_tensor(8.))
            loss += .12*data.repeat_pair_loss(torch,a,y,word=k)
            loss += .08*hard_pairs(score,negative)
            if args.preserve:
                ref = teacher[:,k]-torch.logsumexp(teacher[:,[0,3-k]],dim=1)
                loss += 4*preserve_pairs(score,ref,negative,y==k)
            loss += .3*F.kl_div((a/2).log_softmax(1),(teacher[:,:3]/2).softmax(1),
                                reduction="none").sum(1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        decay.step()
        if step%20==0 or step+1==args.steps:
            losses.append((step,loss.item()))
            print(losses[-1],flush=True)
    restore()
    graph = lower(torch,model.eval())
    from tools.codex_assets.npu_ptq import session
    sim = session(graph)
    run = cached(torch,model)
    state = torch.zeros(1,64,data.HISTORY)
    actual = state.numpy()[:,:,None]
    with torch.no_grad():
        for _ in range(256):
            f = torch.randn(1,32,2)
            logits,state = run(f,state)
            v,actual = sim.run(None,dict(features=f.numpy()[:,:,None],history=actual))
            for a,b in ((logits,v),(state,actual)):
                torch.testing.assert_close(a,torch.from_numpy(b[:,:,0]),atol=.0002,rtol=.0002)
    args.root.mkdir()
    torch.save(model.state_dict(),args.root/"word.pt")
    with (args.root/"word31.onnx").open("xb") as out:
        out.write(graph)
    with (args.root/"train.json").open("x") as out:
        json.dump(dict(seed=args.seed,steps=args.steps,frozen=args.frozen,preserve=args.preserve,losses=losses,
                       graph=sha256(graph).hexdigest(),sequence=selection.hexdigest(),
                       sources=mentor.details,windows=mentor.draws,hard=mentor.hard_count),out,allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--seed",type=int,default=1212)
    p.add_argument("--steps",type=int,default=96)
    p.add_argument("--frozen",action="store_true")
    p.add_argument("--preserve",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    if args.steps<2 or (args.root.exists() and not args.dry_run):
        p.error("require at least two updates and fresh destination")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    items = data.training_data(torch,args.package,BUILD/"iford-model21/research")
    if args.dry_run:
        init()
        return
    data.fit(torch,items,args.steps,args.seed,"D",kind="mixed",transfer="continuous",
             pool=BUILD/"iford-cascade35/pool",colored=True,room=True,overlap=.06,
             stream_trainer=lambda *batch:train(args,*batch))


if __name__=="__main__":
    main()
