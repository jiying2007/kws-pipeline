"""Train the nine-output cached encoder with intermediate acoustic supervision."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from tools.codex_assets.iford_train55 import BUILD,data,lower,cached,hard_pairs,preserve_pairs,init
from tools.codex_assets.iford_teacher import enrich
from tools.codex_assets.iford_train56 import META,pinned
from tools.codex_assets.npu_ptq import session


def alignment_loss(pred,target):
    # Ignore missing and low-confidence labels, including padded frames.
    latent = target[:,:,10:]
    valid = latent.square().sum(-1)>.5
    position = target[:,:,6:10]
    mask = valid.unsqueeze(-1)&(position>=0)
    cos = 1-F.cosine_similarity(pred[:,:,4:],latent,dim=-1)
    ce = F.binary_cross_entropy_with_logits(pred[:,:,:4],position.clamp_min(0),
                                            pos_weight=pred.new_full((4,),16.),reduction="none")
    return (cos*valid).sum()/valid.sum().clamp_min(1)+.6*(ce*mask).sum()/mask.sum().clamp_min(1)


def event_margin(score,labels,negative,word):
    """Compare one best uninterrupted pair per complete target to hard negatives."""
    valid = labels==word
    starts = valid&~F.pad(valid[:,:-1],(1,0))
    ids = starts.flatten().long().cumsum(0).reshape_as(labels)
    mask = valid[:,1:]&valid[:,:-1]
    bg = negative[:,1:]&negative[:,:-1]
    pair = torch.minimum(score[:,1:],score[:,:-1])
    if not mask.any() or not bg.any():
        return score.sum()*0
    idx = ids[:,1:][mask]
    best = score.new_full((int(starts.sum())+1,),-torch.inf)
    best.scatter_reduce_(0,idx,pair[mask],reduce="amax",include_self=True)
    hits = best[torch.isfinite(best)]
    peaks = pair[bg].topk(min(int(bg.sum()),32)).values
    return F.softplus(2.+peaks[None,:]-hits[:,None]).mean()


def export(model,root,info):
    graph = lower(torch,model.eval())
    ort = session(graph)
    stream = cached(torch,model)
    state = torch.zeros(1,64,data.HISTORY)
    history = state.numpy()[:,:,None]
    with torch.no_grad():
        for _ in range(256):
            x = torch.randn(1,32,2)
            z,state = stream(x,state)
            a,history = ort.run(None,dict(features=x.numpy()[:,:,None],history=history))
            for ref,out in ((z,a),(state,history)):
                torch.testing.assert_close(ref,torch.from_numpy(out[:,:,0]),atol=.0002,rtol=.0002)
    root.mkdir()
    torch.save(model.state_dict(),root/"word.pt")
    with (root/"word31.onnx").open("xb") as f:
        f.write(graph)
    with (root/"train.json").open("x") as f:
        json.dump(dict(info,graph=sha256(graph).hexdigest()),f,allow_nan=False)


def train(args,stream,mentor,length,selection):
    _,base = init()
    model = deepcopy(base).requires_grad_(True).train()
    heads = nn.ModuleList([nn.Conv1d(64,324,1) for _ in range(2)])
    states = []
    hooks = [m.register_forward_pre_hook(lambda m,v: states.append(v[0]))
             for m in (model.blocks[3],model.words)]
    opt = torch.optim.AdamW([dict(params=model.parameters(),lr=1.8e-5),
                             dict(params=heads.parameters(),lr=.002)])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps)
    avg = deepcopy(base)
    losses = []
    for step in range(args.steps):
        if step==args.steps//2:
            restore = data.fake_quantize(torch,model)
        xs,ys,aux,neg,_ = zip(*(stream() for _ in range(12)))
        target = torch.stack(aux)
        mined = mentor.sample(length)
        x = torch.cat((torch.stack(xs),mined))
        y = F.pad(torch.stack(ys),(0,0,0,len(mined)))
        negative = F.pad(torch.stack(neg),(0,0,0,len(mined)),value=True)&(y==0)
        prior,z = base(x),model(x)
        loss = .5*F.smooth_l1_loss(z,prior)
        for k in (1,2):
            def odds(a):
                return a[:,k]-torch.logsumexp(a[:,[0,3-k]],1)
            loss += .12*data.repeat_pair_loss(torch,z,y,word=k)
            loss += 4*preserve_pairs(odds(z),odds(prior),negative,y==k)
            loss += .04*hard_pairs(odds(z),negative)
            if args.mode=="margin":
                loss += .20*event_margin(odds(z),y,negative,k)
        if args.mode in ("joint","margin"):
            phone = target[:,:,:6]
            loss -= .25*(phone*z[:12,3:].transpose(1,2).log_softmax(-1)).sum(-1).mean()
            for head,h in zip(heads,states):
                loss += .12*alignment_loss(head(h[:12,:,-y.shape[1]:]).transpose(1,2),target)
        if len(states)!=2:
            raise ValueError("teacher taps changed")
        states.clear()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([*model.parameters(),*heads.parameters()],2.,error_if_nonfinite=True)
        opt.step()
        decay.step()
        with torch.no_grad():
            for name,value in avg.named_parameters():
                layer,attr = name.rsplit(".",1)
                src = model.get_submodule(layer)
                w = src.parametrizations.weight.original if attr=="weight" and hasattr(src,"parametrizations") else getattr(src,attr)
                value.lerp_(w,.08)
        if step%40==0 or step+1==args.steps:
            losses.append([step,float(loss.detach())])
            print(losses[-1],flush=True)
    restore()
    for hook in hooks:
        hook.remove()
    export(avg,args.root,dict(seed=args.seed,steps=args.steps,mode=args.mode,teacher=META,
           sequence=selection.hexdigest(),losses=losses,windows=mentor.draws,hard=mentor.hard_count,
           sources=mentor.details,overlap=.25,qat=args.steps-args.steps//2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=160)
    p.add_argument("--mode",choices=("joint","control","margin"),required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    if args.steps<2 or (args.root.exists() and not args.dry_run):
        p.error("fresh output and at least two steps required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    root = BUILD/"iford-teacher32/targets"
    meta = json.loads(pinned(root/"teachers.json",META))
    items = enrich(torch,data.training_data(torch,args.package,BUILD/"iford-model21/research"),root,"both")
    weak = {a["pcm"] for a in meta["alignment"] if min(a["confidence"])<.005}
    for _,k,_,target,key in items:
        if k and key in weak:
            target[:,6:10] = -1.
    if not args.dry_run:
        data.fit(torch,items,args.steps,args.seed,"D",kind="mixed",transfer="continuous",
                 pool=BUILD/"iford-cascade35/pool",room=True,colored=True,overlap=.25,
                 stream_aux=True,stream_trainer=lambda *b:train(args,*b))


if __name__=="__main__":
    main()
