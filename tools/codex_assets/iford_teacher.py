"""Offline teacher targets for the frozen synthetic training split only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import iford_funasr as fun, iford_word_stream as word, npu_ptq

ZIP = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
ENCODER = "859cd6decc23f35e6ddb3a6ddb7172a57f6de7b54288728c2433ab94b7635c59"
TOKENS = (0,1027,1401,1462,2093)


def align(scores, gap=2):
    """Maximum product ordered subsequence. Keep repeated positions distinct."""
    import numpy as np
    if gap<1 or scores.ndim!=2 or scores.shape[1]!=4 or len(scores)<3*gap+1:
        raise ValueError("need four feasible ordered positions")
    if not np.isfinite(scores).all() or (scores<0).any():
        raise ValueError("invalid probabilities")
    value = np.log(np.maximum(scores,1e-12))
    best = value[:,0]
    history = []
    for j in range(1,4):
        running = np.maximum.accumulate(best)
        indices = np.maximum.accumulate(np.where(best==running,np.arange(len(best)),0))
        history.append(indices)
        best = np.concatenate((np.full(gap,-np.inf),running[:-gap]+value[gap:,j]))
    path = [int(best.argmax())]
    for indices in reversed(history):
        path.append(int(indices[path[-1]-gap]))
    return path[::-1]


def encode(session, wave):
    import numpy as np
    import kaldi_native_fbank as knf
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    bank = knf.OnlineFbank(opts)
    bank.accept_waveform(16000,wave.tolist())
    bank.input_finished()
    x = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
    inputs = session.get_inputs()[1:]
    state = [np.zeros([1 if n=="N" else n for n in i.shape],
                      np.int64 if i.type=="tensor(int64)" else np.float32) for i in inputs]
    outputs = []
    for start in range(0,len(x),32):
        chunk = x[start:start+45]
        data = np.pad(chunk,((0,45-len(chunk)),(0,0)),constant_values=-15.94)
        y,*state = session.run(None,dict(x=data[None],**{i.name:v for i,v in zip(inputs,state)}))
        if y.shape!=(1,8,320) or len(state)!=len(inputs):
            raise ValueError("unexpected Zipformer interface")
        outputs.append(y[0])
    return np.concatenate(outputs)[:(len(x)+3)//4]


def enrich(torch, rows, root, mode):
    """Append training-only hidden and occurrence targets. No runtime dependency."""
    info = json.loads((root/"teachers.json").read_text())
    path = root/"teachers.pt"
    if (info["encoder"]!=ENCODER or info["files"]!=fun.PINS or
            info["pcm"]!=[item[-1] for item in rows] or
            sha256(path.read_bytes()).hexdigest()!=info["digest"]):
        raise ValueError("teacher cache mismatch")
    records = torch.load(path,map_location="cpu",weights_only=True)
    targets = {a["pcm"]:a for a in info["alignment"]}
    center = torch.cat([r["hidden"] for r in records.values()]).mean(0)
    enriched = []
    for wave,k,end,base,key in rows:
        data = records[key]
        n = (len(wave)+319)//320
        t = torch.arange(n)
        old = torch.nn.functional.pad(base[:n],(0,0,0,max(0,n-len(base))))
        hidden = data["hidden"]
        z = torch.nn.functional.normalize(hidden[(t//2).clamp_max(len(hidden)-1)]-center,dim=1)
        position = torch.zeros(n,4)
        if mode in ("phone","both","soft"):
            probs = data["soft"]
            soft = probs[(t*2/3).round().long().clamp_max(len(probs)-1)]
            old = torch.where(old.sum(1,keepdim=True)>0,(old+soft)*.5,soft)
        if mode in ("phone","both","positions","masked") and k:
            a = targets[key]
            if min(a["confidence"])>=.005:
                for j,p in enumerate(a["path"]):
                    position[:,j] = torch.exp(-.5*((t-p)/1.25)**2)
            elif mode=="masked":
                position.fill_(-1.)
        aux = torch.cat([old,position,z],1)
        enriched.append((wave,k,end,aux,key))
    return enriched


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--root",type=Path,default=ROOT/"build/iford-bench31")
    p.add_argument("--source",type=Path,default=ROOT/"build/iford-model21/research")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    import torch
    torch.set_num_threads(1)
    raw = (a.root/ZIP/"encoder-epoch-12-avg-2-chunk-16-left-64.onnx").read_bytes()
    files = [a.root/name for name in fun.PINS]
    if sha256(raw).hexdigest()!=ENCODER or any(
            sha256(f.read_bytes()).hexdigest()!=fun.PINS[f.name] for f in files):
        raise ValueError("teacher drift")
    session = npu_ptq.session(raw)
    shift,scale = [torch.tensor([float(z) for z in line.split("[")[1].split("]")[0].split()])
                   for line in files[0].read_text().splitlines() if line.startswith("<LearnRateCoef>")]
    params = torch.load(files[1],weights_only=True,map_location="cpu")
    rows = word.training_data(torch,a.package,a.source)
    records = {}
    audit = []
    for wave,k,end,_,key in rows:
        pcm = (wave*32768).short().numpy().tobytes()
        if sha256(pcm).hexdigest()!=key:
            raise ValueError("PCM round trip failed")
        hidden = torch.from_numpy(encode(session,wave))
        probs = fun.fsmn(torch,fun.features(torch,pcm,shift,scale),params).softmax(1)[:,TOKENS]
        probs = torch.cat((probs,(1-probs.sum(1,keepdim=True)).clamp_min(0)),1)
        if not torch.isfinite(hidden).all() or not torch.isfinite(probs).all():
            raise ValueError("invalid targets")
        path = []
        if k:
            ids = [1,2,3,4] if k==1 else [3,4,3,4]
            peaks = align(probs[:,ids].numpy())
            confidence = [float(probs[t,i]) for t,i in zip(peaks,ids)]
            path = [round(t*1.5) for t in peaks]
            audit.append(dict(pcm=key,label=k,end=end,path=path,confidence=confidence))
        records[key] = dict(hidden=hidden,soft=probs,path=path)
        if a.dry_run:
            return
    a.output.mkdir(parents=True)
    torch.save(records,a.output/"teachers.pt")
    info = dict(encoder=ENCODER,files=fun.PINS,pcm=[r[-1] for r in rows],alignment=audit,
                digest=sha256((a.output/"teachers.pt").read_bytes()).hexdigest())
    (a.output/"teachers.json").write_text(json.dumps(info))
    print(len(records),len(audit),info["digest"])


if __name__=="__main__":
    main()
