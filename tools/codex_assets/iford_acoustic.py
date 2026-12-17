"""Train whole-word proposals and calibrate full FSMN CTC sequence scores."""
import argparse
import ctypes
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import iford_cascade as cascade, iford_voices as voices, npu_pair as pair


def variants(torch, pcm, label):
    yield pcm
    if label != 2:
        return
    x = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
    active = (x.abs() > .06*x.abs().max()).nonzero().flatten()
    a, b = int(active[0]), int(active[-1])
    for ratio, drop in ((.72,.97), (1.28,.72), (.45,.8)):
        lo, hi = a+(b-a)//5, a+(b-a)//2
        middle = x[lo:hi]*(1-drop*torch.hann_window(hi-lo, periodic=False))
        y = torch.nn.functional.interpolate(middle[None,None], size=round(len(middle)*ratio),
                                             mode="linear", align_corners=False)
        yield torch.cat((x[:lo], y.flatten(), x[hi:])).round().short().numpy().tobytes()


def pool(np, logits):
    relative = np.clip((logits[:,1:5]-logits[:,:5].max(1,keepdims=True))/8, -1, 0)
    frames = np.pad(relative, ((47,0),(0,0)), constant_values=-1)
    windows = np.lib.stride_tricks.sliding_window_view(frames,48,axis=0)
    return windows.reshape(-1,4,12,4).max(3).transpose(0,2,1).reshape(-1,48)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("package","lib","graph","student"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.dry_run and (not args.output or args.output.exists()):
        p.error("need fresh --output")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(28)
    groups, _ = pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    rows = voices.rows(groups, True)
    window = cascade.verify.Window(args.package,args.lib)
    seq = window.lib.sequence_features
    ptr = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    seq.argtypes = [ptr, ctypes.c_uint, ptr]
    seq.restype = None
    bridge = cascade.stress.evaluation.pair.Bridge(cascade.stress.vote.R7/"bridge.so")
    ptq = cascade.stress.npu_ptq
    graph = cascade.student_graph(args.student)
    student = ptq.session(graph)
    teacher = ptq.session(pair.bound(args.graph,voices.HAO4))
    xs, ys, qs, labels, hashes = [], [], [], [], []
    for meta, _, pcm, label, _ in rows:
        for clip in variants(torch, pcm, label if "_replace_" not in meta["name"] else 2):
            raw = clip + bytes(12800+(-len(clip))%1280)
            logits = ptq.replay(student,bridge.features(raw))
            feats = pool(np,logits)
            if label:
                # Use a window around the last vowel even if it loses to blank.
                start = len(logits)//2
                peak = start+int((logits[start:,4]-logits[start:,:4].max(1)).argmax())
                selected = feats[peak:min(peak+6,len(feats))]
            else:
                selected = feats[::3]
            xs.extend(selected)
            ys.extend([label]*len(selected))
            v,n = window.features(raw[-77280:])
            scores = teacher.run(None, {"features":v.transpose(0,3,1,2)})[0][0,:,0,:n].T
            out = np.zeros(2,np.float32)
            seq(np.ascontiguousarray(scores),n,out)
            qs.append(out)
            labels.append(label)
            hashes.append(pair.sha(clip))
    x,y = torch.tensor(np.stack(xs)), torch.tensor(ys)
    q = torch.tensor(np.stack(qs)).clamp_min(1e-12).log()
    target = torch.tensor(labels)
    # Positive slope calibration on train voices only.
    net = torch.nn.Sequential(torch.nn.Linear(48,24),torch.nn.ReLU(),torch.nn.Linear(24,3))
    w = torch.nn.Parameter(torch.ones(2))
    bias = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([*net.parameters(),w,bias],lr=.015)
    for _ in range(240):
        opt.zero_grad()
        ce = torch.nn.functional.cross_entropy(net(x),y,reduction="none")
        loss = sum(ce[y==k].mean() for k in range(3)) + ce[y==0].topk(64).values.mean()
        for k in range(2):
            z = q[:,k]*w[k]+bias[k]
            pos = target==k+1
            loss = loss + torch.nn.functional.softplus(-z[pos]).mean()
            loss = loss + 5*torch.nn.functional.softplus(z[~pos]).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            w.clamp_(min=.05)
    params = [v.detach().flatten().tolist() for v in [*net.parameters(),w,bias]]
    print("train",target.bincount().tolist(),"calibration",params[-2:],
          "sequence",[(int(((q[:,k]*w[k]+bias[k]>0)&(target==k+1)).sum()),
                       int(((q[:,k]*w[k]+bias[k]>0)&(target!=k+1)).sum())) for k in range(2)])
    if args.dry_run:
        return
    args.output.mkdir(parents=True)
    report = dict(split="train",teacher=voices.HAO4,student=pair.sha(graph),pcm=hashes,
                  source=pair.sha(Path(__file__).read_bytes()),lib=pair.sha(args.lib.read_bytes()),
                  counts=target.bincount().tolist())
    (args.output/"training.json").write_text(json.dumps(report,indent=2))
    lines = ["#pragma once"]
    for name,values in zip(("first_w","first_b","final_w","final_b","scale","bias"),params):
        data = ",".join(float(v).hex()+"f" for v in values)
        lines.append("static const float acoustic_"+name+"[]={"+data+"};")
    (args.output/"acoustic_weights.h").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
