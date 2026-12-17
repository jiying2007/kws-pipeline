"""Research only. Fit causal proposal and FSMN rescoring heads on training voices."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_joint37 import ROOT, npu_ptq, verifier
from tools.codex_assets.iford_confidence38 import evidence
from tools.codex_assets import iford_voices, npu_pair
from frontend import features


def primary(net, raw, *, return_logits=False):
    x = features(torch.frombuffer(bytearray(bytes(160)+raw+bytes(-len(raw)%1280)),
                                  dtype=torch.int16).float()/32768).numpy()
    state = np.zeros(net.get_inputs()[1].shape, np.float32)
    out = []
    for i in range(0, len(x), 2):
        z, state = net.run(None, dict(features=x[i:i+2].T[None,:,None,:], history=state))
        out.append(z[0,:,0].T)
    z = torch.from_numpy(np.concatenate(out))
    return primary_features(z,return_logits=return_logits)


def primary_features(z, *, return_logits=False):
    if z.ndim!=2 or z.shape[1]!=9 or not torch.isfinite(z).all():
        raise ValueError("invalid nine-channel primary")
    w, p = [v.softmax(1).numpy() for v in (z[:,:3], z[:,3:])]
    base = evidence(w, p).reshape(len(w)-1, -1)
    # Trailing syllable peaks in four nonoverlapping 200 ms intervals.
    h = np.lib.stride_tricks.sliding_window_view(np.pad(p[1:,1:], ((39,0),(0,0))),40,axis=0)
    context = h.reshape(len(base),5,4,10).max(-1).reshape(len(base),-1)
    result = w, p, np.column_stack((base,context))
    return (*result,z.numpy()) if return_logits else result


def secondary(logits):
    """Retain full-vocabulary competition, sum blank/repeat paths, require four onsets."""
    if logits.ndim != 2 or logits.shape[1] != 2601 or not np.isfinite(logits).all():
        raise ValueError("bad FSMN logits")
    p = torch.from_numpy(logits).softmax(1)[:, [0,1027,1401,1462,2093]].numpy()
    ids = np.array([[1,0,2,0,3,0,4],[3,0,4,0,3,0,4]])
    state = np.zeros((2,7))
    paths = []
    for row in p:
        mass = state.copy()
        mass[:,0] += 1.
        mass[:,1:] += state[:,:-1]
        mass[:,2::2] += state[:,:-2:2]
        mass[:,6] -= state[:,6]
        state = mass * row[ids]
        paths.append(state[:,6])
    tail = np.array(paths[-20:])
    return np.log(np.maximum(np.r_[tail.max(0), tail.sum(0)], 1e-12))


def fit(x, y, seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    if set(y.tolist()) != {0,1,2} or not torch.isfinite(x).all():
        raise ValueError("invalid training set")
    mean, std = x.mean(0), x.std(0).clamp_min(.05)
    x = ((x-mean)/std).clamp(-6,6)
    net = torch.nn.Sequential(torch.nn.Linear(x.size(1),16),torch.nn.ReLU(),torch.nn.Linear(16,2))
    opt = torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.05)
    for _ in range(100):
        z = net(x)
        loss = 0.
        for k in range(2):
            pos = y == k+1
            neg = torch.nn.functional.softplus(z[~pos,k])
            loss += torch.nn.functional.softplus(-z[pos,k]).mean()+neg.mean()
            loss += .5*neg.topk(max(1,len(neg)//10)).values.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [a.detach().tolist() for a in (mean,std,*net.parameters())]


def predict(head, x):
    mean,std,w,b,u,c = [np.asarray(v) for v in head]
    h = np.maximum(np.clip((x-mean)/std,-6,6) @ w.T+b,0)
    return 1/(1+np.exp(-np.clip(h @ u.T+c,-40,40)))


def header(data):
    lines = ["/* Research heads. Training source SHA256 "+data["sources"]+" */", "#pragma once"]
    for name, width in (("primary",32), ("secondary",4)):
        dims = [(width,), (width,), (16,width), (16,), (2,16), (2,)]
        if len(data[name]) != len(dims):
            raise ValueError("bad parameter count")
        for i,(v,shape) in enumerate(zip(data[name],dims)):
            a = np.asarray(v,dtype=np.float32)
            if a.shape != shape or not np.isfinite(a).all() or (i==1 and a.min()<=0):
                raise ValueError("bad parameters")
            body = ",".join(float(x).hex()+"f" for x in a.flatten())
            lines.append(f"static const float h41_{name}{i}[]={{"+body+"};")
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package","model","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--header",type=Path)
    a = parser.parse_args()
    if a.output.exists() or (a.header and (a.header.exists() or a.header==a.output)):
        parser.error("fresh output required")
    torch.set_num_threads(1)
    graph = a.model.read_bytes()
    net = npu_ptq.session(graph)
    check = verifier(a.package,"onnx",detailed=True)
    groups,_ = npu_pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    rows = groups["train"]+iford_voices.rows(groups,True)
    if a.dry_run:
        return
    xs,ys,vs,ts = [],[],[],[]
    rng = np.random.default_rng(41)
    sources = sha256()
    for _,_,raw,k,_ in rows:
        sources.update(sha256(raw).digest())
        signal = np.frombuffer(raw,"<i2").astype(float)
        active = np.flatnonzero(abs(signal)>.08*abs(signal).max())
        if not len(active):
            continue
        for db in (None,10,18):
            x = signal
            if db:
                noise = np.convolve(rng.normal(size=len(signal)),np.ones(7),"same")
                x = signal+noise*np.linalg.norm(signal)/np.linalg.norm(noise)/10**(db/20)
            end = int(active[-1])
            audio = np.rint(x).clip(-32768,32767).astype("<i2").tobytes()+bytes(12800)
            w,p,f = primary(net,audio)
            idx = np.arange(1,len(w))-end//320
            target = (idx>=-3)&(idx<=8)
            keep = ((idx < -15)|(target)) if k else (w[1:,1:].max(1)>.01)
            xs.extend(f[keep])
            ys.extend((target[keep]*k).tolist())
            stop = (end//640+int(rng.integers(5,14)))*1280
            logits,_,_ = check(audio[max(0,stop-77280):stop],0)
            vs.append(secondary(logits))
            ts.append(k)
    result = dict(graph=sha256(graph).hexdigest(),sources=sources.hexdigest(),
                  frames=len(xs),windows=len(vs),primary=fit(xs,ys,41),secondary=fit(vs,ts,42))
    print(result["frames"],result["windows"],result["sources"])
    with a.output.open("x") as fp:
        json.dump(result,fp,allow_nan=False)
    if a.header:
        with a.header.open("x") as fp:
            fp.write(header(result))


if __name__ == "__main__":
    main()
