"""Cached QDQ continuous tests. No microphone, recording or device interaction."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"training")]
from tools.codex_assets.iford_gate35 import bench, propose, verifier, decide, npu_ptq
from tools.codex_assets.iford_word_budget import candidates


def scores(engine,pcm):
    import numpy as np
    import torch
    from frontend import features
    data = bytes(160)+pcm+bytes(-len(pcm)%1280)
    x = features(torch.frombuffer(bytearray(data),dtype=torch.int16).float()/32768).numpy()
    state = np.zeros(engine.get_inputs()[1].shape,np.float32)
    logits = []
    for i in range(0,len(x),2):
        out,state = engine.run(None,dict(features=x[i:i+2].T[None,:,None,:],history=state))
        logits.append(out[0,:3,0].T)
    values = torch.from_numpy(np.concatenate(logits))
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite logits")
    return values.softmax(1).tolist()


def human():
    from tools.codex_assets.pcr02_r1_stress import load
    root = ROOT/"build/himia-hardneg-20260928"
    groups,pcm = load(root)
    split = json.loads((root/"speaker-split.json").read_text())
    if len(groups)!=15 or len(pcm)!=7006:
        raise ValueError("incomplete holdout")
    for i,keys in enumerate(groups.values()):
        if any(Path(k).name.split("_")[0] not in split["holdout_speakers"] for k in keys):
            raise ValueError("speaker drift")
        raw = b"".join(pcm[k] for k in keys)
        yield str(i),raw,[(0,(len(raw)+1279)//1280+18,0,sha256(raw).hexdigest())]


def playback():
    import numpy as np
    c = bench.r.c
    words = [r for r in c.speech_probes(transfer=True) if r[1]>0]
    # eSpeak can be initialized only once per process.
    import subprocess
    import base64
    script = ("import sys,base64;sys.path.insert(0,sys.argv[1]);"
              "from tools.codex_assets.iford_cascade import speech_probes;"
              "print(' '.join(base64.b64encode(r[2]).decode() for r in speech_probes() "
              "if 'conversation' in r[0]))")
    encoded = subprocess.check_output([sys.executable,"-B","-c",script,str(ROOT)],timeout=60)
    bg = [base64.b64decode(row,validate=True) for row in encoded.split()]
    if len(words)!=24 or not bg:
        raise ValueError("missing voices")
    for mode in ("clean","overlap","background"):
        parts,spans = [],[]
        pos = 0
        for j,(_,word,pcm) in enumerate(words):
            x = np.frombuffer(pcm,"<i2").astype(float)
            other = np.frombuffer(bg[j%len(bg)],"<i2").astype(float)
            other = np.resize(other,len(x))
            other *= np.linalg.norm(x)/(np.linalg.norm(other)*10**(.5))
            y = dict(clean=x,overlap=x+other,background=other)[mode]
            raw = np.rint(y).clip(-32768,32767).astype("<i2").tobytes()
            raw += bytes(-len(raw)%1280+8*1280)
            end = pos+len(raw)//1280
            spans.append((pos,end,word if mode!="background" else 0,sha256(raw).hexdigest()))
            parts.append(raw)
            pos = end
        yield mode,b"".join(parts),spans


def baseline_playback(package,path):
    from types import SimpleNamespace
    import tempfile
    c = bench.r.c
    root = ROOT/"build/iford-acoustic28/research"
    lib,image = root/"both28.so",root/"fsmn.img"
    window = c.verify.Window(package,lib)
    bridge = c.stress.evaluation.pair.Bridge(c.stress.vote.R7/"bridge.so")
    graph = c.student_graph(root/"s0c")
    engine = npu_ptq.session(graph)
    second = c.verify.simulator(image,True)
    result = {}
    with tempfile.TemporaryDirectory() as d:
        for name,raw,spans in playback():
            opts = SimpleNamespace(output=Path(d)/(name+".json"),suite="transfer",lib=lib,
                    thresholds=[55,50,60,50],trace_onsets=False,strict=False,first_image=None,
                    student_ipu=None,float_student=False,capacity=None,cases=None,image=image)
            c.replay_suite(opts,window,bridge,[(name,0,raw)],0,
                           lambda x:npu_ptq.replay(engine,x),second,graph,True)
            row, = json.loads(opts.output.read_text())["rows"]
            lo,hi,label,digest = spans[-1]
            spans[-1] = lo,hi+18,label,digest
            result[name] = dict(bench.r.metrics(bench.r.split(row,spans)),pcm=sha256(raw).hexdigest())
            print(name,result[name])
    with path.open("x") as f:
        json.dump(result,f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--suite",choices=("playback","human","baseline"),required=True)
    p.add_argument("--engine",choices=("onnx","s02"),default="s02")
    p.add_argument("--frozen",type=Path,help="reuse thresholds from another controlled model")
    p.add_argument("--key",default="quant")
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    import torch
    torch.set_num_threads(1)
    tag = "" if a.key=="quant" else "-"+a.key
    if a.key not in ("quant","recal"):
        p.error("unknown cascade key")
    path = a.root/(a.suite+"-"+a.engine+tag+".json")
    if a.suite=="baseline":
        if a.engine!="s02" or path.exists() or a.frozen:
            p.error("baseline requires fresh S02 output with original thresholds")
        if not a.dry_run:
            baseline_playback(a.package,path)
        return
    graph = (a.root/"word31.qdq.onnx").read_bytes()
    cascade = json.loads((a.frozen or a.root/"cascade.json").read_text())[a.key]
    digest,_,floor,delay = cascade["identity"]
    if a.frozen:
        digest = json.loads((a.root/"qdq.json").read_text())["model"]
    if digest!=sha256(graph).hexdigest() or path.exists():
        p.error("graph drift or output exists")
    direct = [v/100 for v in cascade["thresholds"]]
    engine = npu_ptq.session(graph)
    verify = verifier(a.package,a.engine)
    results = {}
    for name,raw,spans in (human() if a.suite=="human" else playback()):
        data = raw+bytes(-len(raw)%1280+18*1280)
        rows = []
        checks = 0
        for start,end,w,peak in propose(candidates(scores(engine,data)),floor,delay):
            stop = (end+1)*1280
            if stop>len(data):
                break
            score = 0
            if peak<direct[w-1]:
                checks += 1
                score = verify(data[max(0,stop-77280):stop],w)
            rows.append([start,end,w,peak,score])
        hits = decide(rows,direct)
        if a.suite=="playback":
            # Attach tail events to the last trial.
            lo,_,label,d = spans[-1]
            spans[-1] = (lo,len(data)//1280,label,d)
        results[name] = dict(bench.summary(hits,spans,[""]*len(spans)),seconds=len(raw)/32000,
                             proposals=len(rows),checks=checks,pcm=sha256(raw).hexdigest(),events=hits)
        print(name,len(rows),checks,len(hits),results[name]["hits"],flush=True)
        if a.dry_run:
            return
    with path.open("x") as f:
        json.dump(dict(graph=digest,thresholds=direct,engine=a.engine,streams=results,
                       floor=floor,delay=delay,calibration_graph=cascade["identity"][0]),f)


if __name__=="__main__":
    main()
