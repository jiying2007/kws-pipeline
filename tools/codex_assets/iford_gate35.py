"""Offline continuous word proposals with a finite wait and a frozen PCR02 R1 verifier."""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"training")]
from tools.codex_assets import iford_bench as bench, iford_verify, npu_ptq
from tools.codex_assets.iford_word_budget import replay
from tools.codex_assets.npu_pair import bound


def propose(pairs, floor, delay):
    ready = 0
    for i,(frame,word,confidence) in enumerate(pairs):
        if frame<ready or confidence<floor:
            continue
        ready = frame+30
        end = frame//2+delay
        peak = confidence
        for j in range(i+1,len(pairs)):
            t,w,v = pairs[j]
            if t//2>end:
                break
            if w==word:
                peak = max(peak,v)
        yield frame//2,end,word,peak


def decide(rows, direct):
    return [[end,w] for _,end,w,peak,score in rows
            if peak>=direct[w-1] or score>=(.60 if w==1 else .50)]


def verifier(package, engine, *, detailed=False):
    import numpy as np
    root = ROOT/"build/iford-acoustic28/research"
    lib = root/"both28.so"
    bound(lib,"280f0862d17263060332d38abd1618123191bc5003d2f915ef4f9830638ab84c")
    window = iford_verify.Window(package,lib)
    decode = window.lib.window_scored
    ptr = np.ctypeslib.ndpointer
    decode.argtypes = [ptr(np.float32,flags="C_CONTIGUOUS"),ctypes.c_size_t,ptr(np.uint8),ptr(np.float32)]
    if engine=="s02":
        path = root/"fsmn.img"
        bound(path,"b1fd5246aa7f0ada46ea172e8ee0400fdae62b3e011433b6afa9418169db4953")
        run = iford_verify.simulator(path,True)
    else:
        graph = bound(root/"adapt.onnx","90b571c958fd4ed68afaed4ceefabde4bb17481bb06d8081bf6755f83fc210bf")
        sess = npu_ptq.session(graph)
        def run(x):
            y = sess.run(None,{sess.get_inputs()[0].name:x.transpose(0,3,1,2)})[0]
            return y.reshape(2601,80).T

    def score(pcm,w):
        x,n = window.features(pcm)
        y = np.ascontiguousarray(run(x)[:n],dtype=np.float32)
        events = np.zeros(n,np.uint8)
        values = np.zeros(n,np.float32)
        if y.shape!=(n,2601) or not np.isfinite(y).all() or decode(y,n,events,values):
            raise ValueError("invalid verifier output")
        if detailed:
            return y, events, values
        return max([0.]+[float(v) for k,v in zip(events[-20:],values[-20:]) if k==w])
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--suite",choices=("mixed","repeat","speech","transfer"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--engine",choices=("s02","onnx"),default="s02")
    p.add_argument("--delay",type=int,default=6)
    p.add_argument("--floor",type=float,default=.50)
    p.add_argument("--frozen",type=Path,help="run conditional calls at fixed quant thresholds")
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    if a.output.exists() or not 0<=a.delay<=12 or not .3<=a.floor<=1:
        p.error("invalid new output or proposal settings")
    import torch
    torch.set_num_threads(1)
    raw,spans,names = bench.inputs(a.suite,ROOT/"build/iford-audit29")
    data = json.loads(a.input.read_text())
    entry = data["models"][a.model]
    if (data["pcm"]!=sha256(raw).hexdigest() or data["slots"]!=list(map(list,spans))
            or replay(entry["pairs"],(50,50))!=entry["blocks"]):
        raise ValueError("input or proposal drift")
    direct = None
    if a.frozen:
        prev = json.loads(a.frozen.read_text())["quant"]
        if prev["identity"][1:]!=[a.engine,a.floor,a.delay]:
            raise ValueError("verifier or proposal settings changed")
        direct = [t/100 for t in prev["thresholds"]]
    score = verifier(a.package,a.engine)
    rows = []
    for start,end,w,peak in propose(entry["pairs"],a.floor,a.delay):
        stop = (end+1)*1280
        if stop>len(raw):
            break
        value = (None if direct and peak>=direct[w-1] else score(raw[max(0,stop-77280):stop],w))
        rows.append([start,end,w,peak,value])
        if a.dry_run:
            return
    results = {}
    for percent in (("frozen",) if direct else (0,55,60,65,70,75,80,85,90,95,101)):
        events = decide(rows,direct or [percent/100]*2)
        results[percent] = bench.summary(events,spans,names)
    with a.output.open("x") as f:
        json.dump(dict(model=entry.get("model",entry.get("graph")),pcm=data["pcm"],engine=a.engine,
                       delay=a.delay,floor=a.floor,direct=direct,rows=rows,results=results),f)
    print(a.suite,len(rows),[(t,m["hits"],m["false_events"]) for t,m in results.items()])


if __name__=="__main__":
    main()
