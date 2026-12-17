"""Weight and cache fake quantization on R1 FSMN, using actual L5 training states."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn
from torch.nn import functional as F
from tools.codex_assets.iford_state51 import inc


def fake(x, scale):
    quantized = (x/scale).round().clamp(-127,127)*scale
    return x+(quantized-x).detach()


class FSMN(nn.Module):
    def __init__(self, graph, scales):
        super().__init__()
        self.graph = graph
        self.scales = scales
        self.params = nn.ParameterDict({
            a.name:nn.Parameter(torch.from_numpy(numpy_helper.to_array(a).copy()),
                                requires_grad=not a.name.startswith("logits"))
            for a in graph.graph.initializer if a.name.endswith(("_w","_b"))})

    def weight(self, key, quantize):
        w = self.params[key+"_w"]
        if quantize and key!="logits":
            return fake(w,w.detach().abs().flatten(1).amax(1).clamp_min(1e-8)[:,None,None,None]/127)
        return w

    def forward(self, x, states, quantize=False, protect=()):
        def linear(k, x):
            b = self.params[k+"_b"] if k+"_b" in self.params else None
            return F.linear(x,self.weight(k,quantize)[:,:,0,0],b)
        x = linear("input2",linear("input1",x)).relu()
        updates = []
        for j in range(4):
            z = linear(f"project{j}",x)
            if quantize and j not in protect:
                z = fake(z,self.scales[j])
            z = torch.cat([states[:,j],z],1)
            updates.append(z[:,-11:])
            taps = self.weight(f"memory{j}",quantize)[:,0,0]
            y = (z.unfold(1,12,1)*taps).sum(-1)
            x = linear(f"expand{j}",y).relu()
        return linear("logits",linear("project_out",x)),torch.stack(updates,1)

    def export(self, path):
        graph = onnx.ModelProto()
        graph.CopyFrom(self.graph)
        for a in graph.graph.initializer:
            if a.name in self.params:
                val = self.weight(a.name[:-2],True) if a.name.endswith("_w") else self.params[a.name]
                a.CopyFrom(numpy_helper.from_array(val.detach().numpy(),a.name))
        onnx.checker.check_model(graph,full_check=True)
        with path.open("xb") as f:
            f.write(graph.SerializeToString())


def run_onnx(net,x,s):
    out = net.run(None,dict(features=x.transpose(1,2).unsqueeze(2).numpy(),
                            **{f"state{i}":s[:,i].transpose(1,2).unsqueeze(2).numpy() for i in range(4)}))
    return (torch.from_numpy(out[0][:,:,0].transpose(0,2,1)),
            torch.from_numpy(np.stack([v[:,:,0].transpose(0,2,1) for v in out[1:]],1)))


@torch.no_grad()
def assess(model, samples, quantize, protect=(), exported=None):
    diffs = []
    for x,y in samples:
        state = torch.zeros(1,4,11,128)
        for i in range(len(x)):
            if exported is None:
                v,state = model(x[i:i+1],state,quantize,protect)
            else:
                v,state = run_onnx(exported,x[i:i+1],state)
            diffs.append((v.softmax(-1)[:,:,inc.IDS]-y[i:i+1]).abs().amax(-1))
    d = torch.cat(diffs)
    return dict(frames=d.numel(),mean=d.mean().item(),over01=int((d>.1).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(51)
    w = inc.Window(a.package,inc.LIB)
    graph = inc.s02.stream.model.export(w.raw,chunk=10)
    net = inc.s02.npu_ptq.session(graph)
    groups,_ = inc.heads.npu_pair.corpus(inc.ROOT/"build/data-publish/kws-data-20260930")
    with np.load(a.out/"training.npz") as d:
        if str(d["image"])!=inc.L5_DIGEST or d["pcm"].tolist()!=[inc.sha256(r[2]).hexdigest() for r in groups["train"]]:
            raise ValueError("training identity drift")
        x,state,next_state = [torch.from_numpy(d[k]) for k in ("x","state","next_state")]
    if (state.shape!=(len(x),4,11,128) or next_state.shape!=state.shape or x.shape!=(len(x),10,400)
            or not all(torch.isfinite(t).all() for t in (state,x,next_state))):
        raise ValueError("invalid training cache")
    scales = torch.quantile(next_state.abs().transpose(0,1).flatten(1),.9999,dim=1).clamp_min(1e-6)/127
    model = FSMN(onnx.load_from_string(graph),scales)
    with torch.no_grad():
        for idx in (0,1,len(x)-1):
            xx,ss = x[idx:idx+1],state[idx:idx+1]
            y,s = run_onnx(net,xx,ss)
            out,z = model(xx,ss)
            torch.testing.assert_close(z,s,atol=.001,rtol=.0001)
            torch.testing.assert_close(y.softmax(-1),out.softmax(-1),atol=.0001,rtol=.0001)
        teacher,targets = model(x,state)
        samples = []
        for _,_,raw,_,_ in groups["development_a"]+groups["development_b"]:
            f = inc.s02.stream.features(w,raw+bytes(23040+(-len(raw))%1280))
            chunks = torch.from_numpy(f[:len(f)//10*10]).reshape(-1,10,400)
            s = torch.zeros(1,4,11,128)
            refs = []
            for chunk in chunks:
                y,s = run_onnx(net,chunk[None],s)
                refs.append(y.softmax(-1)[:,:,inc.IDS])
            samples.append((chunks,torch.cat(refs)))
    report = dict(scales=scales.tolist(),before=assess(model,samples,True),
                  float_check=assess(model,samples,False))
    if a.dry_run:
        print(report)
        return
    opt = torch.optim.AdamW(model.parameters(),lr=.00004,weight_decay=0.)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,120)
    for step in range(120):
        b = torch.randint(len(x),(12,))
        z,cache = model(x[b],state[b],True)
        kl = F.kl_div((z/2).log_softmax(-1),(teacher[b]/2).softmax(-1),reduction="none").sum(-1)
        weight = 1+4*teacher[b].softmax(-1)[:,:,inc.IDS[1:]].sum(-1)
        loss = (kl*weight).mean()+.05*F.smooth_l1_loss(cache,targets[b])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        schedule.step()
    report.update(after=assess(model,samples,True),mixed=assess(model,samples,True,(2,3)),
                  weights_only=assess(model,samples,True,(0,1,2,3)))
    path = a.out/"fsmn51.onnx"
    model.export(path)
    report["export"] = assess(model,samples,False,exported=inc.s02.npu_ptq.session(path.read_bytes()))
    if report["export"]["over01"]!=report["weights_only"]["over01"]:
        raise ValueError("export mismatch")
    report["sha256"] = inc.sha256(path.read_bytes()).hexdigest()
    print(report)
    with (a.out/"qat.json").open("x") as f:
        json.dump(report,f,allow_nan=False)


if __name__=="__main__":
    main()
