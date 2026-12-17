"""Joint six-class causal TCN training and packed IFORD export, research only."""
import argparse
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"training")]
from tools.codex_assets import iford_voices as v, npu_r7_train as r7, npu_pair as pair
from tools.codex_assets import npu_ptq as ptq, npu_tcn

HEAD = "9d847402b56d637e559d2973bddbbda4c9b6da2899fef5a5c6110bcaf76669b7"


def protected_margin(torch, x, margin, centers):
    """Project onto the prototype centroid. Suppress low-support rejections."""
    return margin - (6.5 - x @ centers.mean(0)).relu() * 5


def fake_int8(torch, x):
    scale = max(float(x.detach().abs().max()) / 127, 1e-8)
    return torch.fake_quantize_per_tensor_affine(x, scale, 0, -127, 127)


def quantized_trunk(torch, core, inputs):
    """Simulate signed int8 on all 16 affine filters and their activations.

    Floating parameters remain the export source. No observer persists across
    batches, and the board compiler calibrates independently on training data.
    """
    modules = [(name, layer) for name, layer in core.named_modules()
               if isinstance(layer, (torch.nn.Linear, torch.nn.Conv1d))]
    if len(modules) != 16:
        raise ValueError("unexpected TCN filter count")
    weights = {}
    hooks = []
    def pre(layer, args):
        return (fake_int8(torch, args[0]),)
    def post(layer, args, output):
        return fake_int8(torch, output)
    try:
        for name, layer in modules:
            w = layer.weight
            scales = (w.detach().flatten(1).abs().amax(1) / 127).clamp_min(1e-8)
            weights[name + ".weight"] = torch.fake_quantize_per_channel_affine(
                w, scales, torch.zeros_like(scales, dtype=torch.int32), 0, -127, 127)
            hooks.extend([layer.register_forward_pre_hook(pre), layer.register_forward_hook(post)])
        return torch.func.functional_call(core, weights, (inputs,))
    finally:
        for hook in hooks:
            hook.remove()


def fuse(graph, weight, bias, centers=None):
    import onnx
    import numpy as np
    from onnx import helper as h, numpy_helper as nh
    model = onnx.load_from_string(graph)
    g = model.graph
    g.input[0].type.tensor_type.shape.dim[3].dim_value = 13
    g.output[0].type.tensor_type.shape.dim[1].dim_value = 6
    for node in g.node:
        for i, name in enumerate(node.input):
            if name=="features":
                node.input[i]="current"
        for i, name in enumerate(node.output):
            if name=="logits":
                node.output[i]="base"
    def sliced(src, out, start, end, axis):
        args = [src]
        for tag, val in zip(("lo","hi","axis"), (start,end,axis)):
            args.append(out+"_"+tag)
            g.initializer.append(nh.from_array(np.array([val],np.int64),args[-1]))
        return h.make_node("Slice",args,[out],name=out)
    g.node.insert(0,sliced("features","current",11,13,3))
    g.node.append(sliced("base","wo",4,5,1))
    kernel=weight.reshape(12,32).T.copy()[None,:,None,:]
    g.initializer.extend([nh.from_array(kernel,"other_w"),nh.from_array(bias.reshape(1),"other_b")])
    g.node.append(h.make_node("Conv",["features","other_w","other_b"],["margin"],
                   name="competition", kernel_shape=[1,12], dilations=[1,1], strides=[1,1],
                   pads=[0,0,0,0], group=1))
    margin = "margin"
    if centers is not None:
        def op(kind, name, *inputs, **attrs):
            g.node.append(h.make_node(kind, list(inputs), [name], name=name, **attrs))
            return name
        def conv(name, src, weights, bias=0.):
            w = np.ascontiguousarray(weights, dtype=np.float32)
            b = np.full(w.shape[0], bias, dtype=np.float32)
            g.initializer.extend([nh.from_array(w,name+"_w"), nh.from_array(b,name+"_b")])
            return op("Conv",name,src,name+"_w",name+"_b",kernel_shape=[1,w.shape[-1]],
                      dilations=[1,1],strides=[1,1],pads=[0]*4,group=1)
        direction = -centers.mean(0).reshape(12,32).T[None,:,None,:]
        gap = conv("gap","features",direction,6.5)
        penalty = conv("penalty",op("Relu","unsupported",gap),np.full((1,1,1,1),-5))
        margin = op("Add","protected",margin,penalty)
    g.node.extend([h.make_node("Add",["wo",margin],["other"],name="other"),
                   h.make_node("Concat",["base","other"],["logits"],axis=1,name="six")])
    onnx.checker.check_model(model,full_check=True)
    return model.SerializeToString()


def weak_repeats(torch, rows):
    import torch.nn.functional as F
    for meta, _, pcm, label, tokens in list(rows):
        if label!=2 or "_k2_" not in meta.get("name",""):
            continue
        x=torch.frombuffer(bytearray(pcm),dtype=torch.int16).float()
        active=(x.abs()>.06*x.abs().max()).nonzero().flatten()
        a,b=int(active[0]),int(active[-1])
        lo,hi=a+(b-a)//5,a+(b-a)//2
        x[lo:hi]*=1-.85*torch.hann_window(hi-lo,periodic=False)
        for speed in (93,109):
            y=F.interpolate(x[None,None],size=round(len(x)*100/speed),mode="linear",align_corners=False)
            rows.append((dict(name="weak"+str(speed)+"_"+meta["name"]),None,
                         y.round().short().numpy().tobytes(),label,tokens))


def history_batch(torch, x, lengths, count, rng):
    """Build a complete causal past from training clips with independent gaps."""
    pieces=[]
    for _ in range(count):
        remain=254
        rows=[]
        while remain>0:
            index=int(torch.randint(len(x),(1,),generator=rng))
            gap=int(torch.randint(41,(1,),generator=rng))
            row=x[index,:int(lengths[index])]
            if not len(row):
                raise ValueError("empty training feature sequence")
            rows.extend([row.new_zeros((gap,32)),row.flip(0)])
            remain-=gap+len(row)
        pieces.append(torch.cat(rows)[:254].flip(0))
    return torch.stack(pieces)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","package","lib"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--stream-adapt",action="store_true",
                        help="distil cold predictions into continuous, gain-varied contexts")
    parser.add_argument("--freeze", action="store_true",help="Keep the acoustic trunk fixed")
    parser.add_argument("--full-qat", action="store_true",
                        help="Simulate int8 in all TCN filters and the learned competition head")
    parser.add_argument("--head-qat",action="store_true",
                        help="Train the competition filter with simulated int8 and prototype targets")
    parser.add_argument("--prototypes",action="store_true",
                        help="Fuse the centroid of twelve acoustic prototypes and protect noisy positives")
    parser.add_argument("--steps",type=int,choices=(0,8,24),default=8)
    args=parser.parse_args()
    if args.stream_adapt and (args.freeze or not args.steps or args.full_qat):
        parser.error("--stream-adapt requires trainable FP32 trunk and nonzero steps")
    if args.full_qat:
        if args.freeze:
            parser.error("--full-qat requires an unfrozen trunk")
        args.head_qat = True
    if args.head_qat and not (args.prototypes and args.steps):
        parser.error("--head-qat requires --prototypes and nonzero steps")
    if not args.dry_run and (not args.output or args.output.exists()):
        parser.error("need fresh --output")
    import torch
    import numpy as np
    import torch.nn.functional as F
    from research.direct_fit.runner import paired_models
    from research.direct_kws.model import DirectKWSSpec
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    head=json.loads(pair.bound(args.source/"acoustic2/competition.json",HEAD))
    state=pair.bound(args.source/"student/ctc.pt",v.kd.REPEAT_BASE)
    groups,_=pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    rows,_,_=r7.enrich(groups,*r7.scenes.load(ROOT/"build"),"broad")
    rows.extend(v.rows(groups,True))
    if [pair.sha(r[2]) for r in rows]!=head["pcm"]:
        raise ValueError("training split changed")
    weak_repeats(torch,rows)
    x,lengths,labels,tokens,sizes=pair.acoustic(torch,rows)
    hidden,mask,soft=v.hidden_frames(torch,rows,lengths,args.package,args.lib,
                                      args.source/"adapt.onnx",posterior=True)
    print("train",len(rows),"aligned",int(mask.sum()),flush=True)
    if args.dry_run:
        return
    spec=DirectKWSSpec(64,(3,)*7,(1,2,4,8,16,32,64))
    core=paired_models(spec,1212,torch)["ctc"]
    core.load_state_dict(torch.load(io.BytesIO(state),weights_only=True,map_location="cpu")["state_dict"])
    core.eval()
    weight=torch.nn.Parameter(torch.tensor(head["weights"]))
    bias=torch.nn.Parameter(torch.tensor(head["bias"]-5.))
    centers=torch.tensor(head["centers"]) if args.prototypes else None
    ref_w,ref_b=weight.detach().clone(),bias.detach().clone()
    with torch.no_grad():
        old=torch.cat([core(part) for part in x.split(24)],1).transpose(0,1)
    subs=[i for i,r in enumerate(rows) if "_replace_" in r[0].get("name","")]
    hard,valid=v.contrast_masks(torch,old,lengths,subs)
    if args.stream_adapt:
        quiet=pair.acoustic(torch,[(m,u,np.rint(np.frombuffer(p,"<i2")*.25).astype("<i2").tobytes(),k,t)
                                   for m,u,p,k,t in rows])[0]
    opt=torch.optim.Adam([dict(params=core.parameters(),lr=0 if args.freeze else (8e-5 if args.stream_adapt else 2e-6)),
                          dict(params=[weight,bias],lr=.0005)])
    rng=torch.Generator().manual_seed(1212)
    groups_idx=[hard.any(1),labels==2,labels==1,labels==0]
    history=[]
    for _ in range(args.steps):
        idx=torch.cat([z.nonzero().flatten()[torch.randperm(int(z.sum()),generator=rng)[:6]] for z in groups_idx])
        n=int(lengths[idx].max())
        inp=x[idx,:n]
        opt.zero_grad()
        captured=[]
        hook=core.out_proj.register_forward_pre_hook(lambda _,a: captured.append(a[0]))
        try:
            base=(quantized_trunk(torch,core,inp) if args.full_qat else core(inp)).transpose(0,1)
        finally:
            hook.remove()
        contexts=F.pad(inp,(0,0,11,0)).unfold(1,12,1).transpose(2,3).flatten(2)
        if args.head_qat:
            clean = contexts
            contexts = fake_int8(torch,clean)
            margin = fake_int8(torch,contexts @ fake_int8(torch,weight) + bias)
        else:
            margin=contexts@weight+bias
        if args.prototypes:
            margin=protected_margin(torch,contexts,margin,centers)
        six=torch.cat((base,base[...,4:5]+margin[...,None]),-1)
        anchor=F.kl_div(base.log_softmax(-1),old[idx,:n].softmax(-1),reduction="none").sum(-1)
        aligned=mask[idx,:n]
        distill=F.kl_div(six.log_softmax(-1),soft[idx,:n],reduction="none").sum(-1)
        relation=v.relation_loss(torch,captured[0],hidden[idx,:n],aligned)
        pos=valid[idx,:n] & (old[idx,:n].argmax(-1)==4) & ~hard[idx,:n]
        contrast=F.softplus(-margin[hard[idx,:n]]).mean()+F.softplus(margin[pos]).mean()
        weak=labels[idx]==2
        ctc=F.ctc_loss(six[weak].transpose(0,1).log_softmax(-1),
                       torch.tensor([[3,4,3,4]]*int(weak.sum())),lengths[idx][weak],
                       torch.full((int(weak.sum()),),4,dtype=torch.long))
        loss=20*anchor[valid[idx,:n]].mean()+distill[aligned].mean()+relation+contrast+.1*ctc
        if args.stream_adapt:
            past=history_batch(torch,x,lengths,len(idx),rng)
            low=torch.rand((len(idx),1,1),generator=rng)<.5
            current=torch.where(low,quiet[idx,:n],inp)
            live=core(torch.cat((past,current),1))[254:].transpose(0,1)
            teacher=old[idx,:n].softmax(-1)
            consistency=F.kl_div(live.log_softmax(-1),teacher,reduction="none").sum(-1)
            loss=loss+10*consistency[valid[idx,:n]].mean()
        if args.head_qat:
            # Full cosine bank is a training-only teacher. Keep difficult
            # substitutions under label supervision even if the bank misses.
            similarity=(F.normalize(clean,dim=-1) @ centers.T).amax(-1)
            ref=torch.minimum(clean @ ref_w + ref_b, (similarity-.86)*40)
            region=pos | hard[idx,:n]
            loss=loss+F.binary_cross_entropy_with_logits(margin[region],ref[region].sigmoid())
            noisy=fake_int8(torch,clean[pos]+.12*torch.randn(clean[pos].shape,generator=rng))
            z=noisy @ fake_int8(torch,weight)+bias
            loss=loss+F.softplus(protected_margin(torch,noisy,z,centers)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(core.parameters())+[weight,bias],5,error_if_nonfinite=True)
        opt.step()
        history.append(float(loss.detach()))
    with torch.no_grad():
        raw=npu_tcn.export_graph(torch,core,2)
        packed=fuse(ptq.packed_graph(raw),weight.numpy(),bias.numpy(),
                    centers.numpy() if args.prototypes else None)
        runner=ptq.session(packed)
        feeds=[]
        train,lens=pair.acoustic(torch,groups["train"])[:2]
        for seq,n in zip(train,lens):
            seq=seq[:n]
            scores=ptq.replay(runner,seq.numpy(),feeds,stride=1)
            b=core(seq[None])[:,0]
            contexts=F.pad(seq,(0,0,11,0)).unfold(0,12,1).transpose(1,2).flatten(1)
            delta=contexts@weight+bias
            if args.prototypes:
                delta=protected_margin(torch,contexts,delta,centers)
            target=torch.cat((b,b[:,4:5]+delta[:,None]),1)
            np.testing.assert_allclose(scores,target.numpy(),atol=.0002,rtol=.0001)
    out=args.output
    dense=out/"dense"
    dense.mkdir(parents=True)
    (dense/"ctc.packed.onnx").write_bytes(packed)
    (out/"ctc.onnx").write_bytes(raw)
    q=dense/"ctc.qdq.onnx"
    ptq.quantize(packed,feeds,q,expected_convs=19 if args.prototypes else 17)
    recipe=dict(strategy="six", steps=args.steps,teacher=v.HAO4,head=HEAD,base=v.kd.REPEAT_BASE,
                pcm=[pair.sha(r[2]) for r in rows], aligned=int(mask.sum()),hard=int(hard.sum()),
                classes=["blank","ni","hao","xiao","wo","other"], loss=history,
                sources={p.name:pair.sha(p.read_bytes()) for p in (Path(__file__),Path(v.__file__),args.lib)})
    recipe.update(prototypes=args.prototypes, frozen_trunk=args.freeze,
                  head_qat=args.head_qat, full_qat=args.full_qat)
    if args.stream_adapt:
        recipe.update(history_frames=254,augmentation_gain=.25,history_seed=1212)
    doc=dict(catalog_sha256=pair.CATALOG,recipe=recipe,arms=dict(ctc=dict(graph_sha256=pair.sha(raw))))
    (out/"pair.json").write_text(json.dumps(doc,allow_nan=False,indent=2))
    record=dict(pair_sha256=pair.sha((out/"pair.json").read_bytes()),packed=True,float_head=False,
                calibration_split="train",stride=1,arms=dict(ctc=dict(sha256=pair.sha(q.read_bytes()),
                fp32_sha256=pair.sha(packed),calibration_blocks=len(feeds))))
    (dense/"ptq.json").write_text(json.dumps(record,indent=2))
    print("exported",len(feeds),history)


if __name__=="__main__":
    main()
