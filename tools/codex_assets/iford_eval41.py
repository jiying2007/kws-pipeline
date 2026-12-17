"""Ablate a temporal first head, soft FSMN verification and independent FSMN search."""
import argparse
from hashlib import sha256
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_heads41 import primary, secondary, predict
from tools.codex_assets.iford_joint37 import inputs, joint, bench, verifier, npu_ptq


def candidate_coverage(spans, run):
    """Separate no proposal from wrong-word proposals, once per positive trial."""
    counts = [dict(correct=0,wrong_only=0,absent=0,scan_recovered=0) for _ in range(2)]
    for start,end,label,_ in spans:
        if label not in (1,2):
            continue
        words = {w for t,w in run["candidates"] if start<=t<end}
        item = counts[label-1]
        item["correct" if label in words else "wrong_only" if words else "absent"] += 1
        hits = [w for t,w in run["events"] if start<=t<end]
        if hits==[label] and label not in words and any(
                start<=t<end and w==label and kind=="independent" for t,w,kind in run["extra"]):
            item["scan_recovered"] += 1
    return counts


def independent(raw, stride=15, dense=False):
    """Schedule from actual input activity only, six blocks ahead of inference."""
    x = np.frombuffer(raw, "<i2").astype(np.int32)
    level = np.abs(x[:len(x)//640*640].reshape(-1,640)).mean(1)
    for end in range(6 if dense else stride-1,len(level),1 if dense else stride):
        if dense and end%stride not in (7,stride-1):
            continue
        if level[max(0,end-17):end-5].max() >= 512:
            yield end


def evaluate(raw, spans, names, proposals, new, check, soft, search, busy, limit=.35,
             cutoff=.60, guard=30, repeat=.90, scan_soft=None, correction=None,
             dense=False):
    n = len(raw)//1280
    plans = {t:(w,v,"base") for _,t,w,v in proposals if t<n}
    # Candidates never displace an existing primary. A standard onset cancels
    # speculative staging. Suppress only duplicate output from a new branch.
    learned_starts = {}
    if new is not None:
        for i in np.flatnonzero(new.max(1)>=limit):
            learned_starts.setdefault((int(i)+1)//2,int(new[i].argmax())+1)
    scans = {end-6 for end in independent(raw,dense=dense)} if search else set()
    ready, pending = 0, None
    for t in sorted(busy | scans | set(learned_starts)):
        if pending and pending[0]<t:
            if pending[0]<n:
                plans[pending[0]]=pending[1:]
            pending=None
        if t in busy:
            ready,pending=t+9,None
        elif t in learned_starts and t>=ready:
            pending=(t+6,learned_starts[t],-1.,"learned")
            ready=t+15
        elif t in scans and not pending:
            pending=(t+6,0,-1.,"independent")
    if pending and pending[0]<n:
        plans[pending[0]]=pending[1:]
    until = [0,0,0]
    last = {}
    events, extra, requests = [], [], []
    for end,(w,peak,kind) in sorted(plans.items()):
        rescue = peak<0
        if w and not rescue and end<=until[w]:
            peak=-1.
        if not w or peak<(.5,.7)[w-1]:
            requests.append(end)
            hard, learned = check(end)
            if (w and correction is not None and not hard[w-1] and
                    hard[2-w]>=max(correction,(.6,.5)[2-w])):
                w,kind = 3-w,"corrected"
            elif not w and scan_soft and not max(hard):
                w = int(np.argmax(learned))+1
                if learned[w-1] < max(scan_soft[w-1], (.6,.5)[w-1]):
                    continue
                kind = "independent-soft"
            elif not w:
                w = int(np.argmax(hard))+1
                if hard[w-1] < (.6,.5)[w-1]:
                    continue
                if w == 2 and learned[1] < repeat:
                    continue
            if kind!="independent-soft" and hard[w-1] < (.6,.5)[w-1]:
                if not soft or learned[w-1]<cutoff or max(hard)>0:
                    continue
                kind = "soft" if kind!="independent" else "independent-soft"
            if rescue and kind=="base":
                until[w]=end+30
        if w in last and end-last[w][0]<guard and (kind!="base" or last[w][1]!="base"):
            continue
        last[w]=(end,kind)
        events.append([end,w])
        if kind!="base":
            extra.append([end,w,kind])
    result = bench.summary(events,spans,names)
    result.update(checks=len(requests),extra=extra,events=events,requests=requests,
                  candidates=[[t,w] for t,(w,_,_) in sorted(plans.items()) if w])
    result["coverage"] = candidate_coverage(spans,result)
    return result


def streams(suite, shard):
    if suite != "human":
        yield from inputs(suite)
        return
    from tools.codex_assets.iford_stream35 import human
    for i,(name,raw,spans) in enumerate(human()):
        if shard is None or i%3==shard:
            yield name,raw+bytes(-len(raw)%1280+18*1280),spans,[""]


def replay_r1(program, raw, spans, names):
    from tools.codex_assets.pcr02_qivw_pair import parse_replay
    result = subprocess.run([program.resolve()], input=raw, capture_output=True,
                            timeout=300, check=True)
    ids = parse_replay(result, raw)
    events = [[(json.loads(line)["end_sample"]-1)//640, word]
              for line,word in zip(result.stdout.splitlines(), ids)]
    return dict(bench.summary(events,spans,names), events=events,
                program=sha256(program.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("package","model","heads","gate","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--suite",choices=("mixed","repeat","speech","transfer","playback","human"),required=True)
    p.add_argument("--shard",type=int,choices=(0,1,2))
    p.add_argument("--engine",choices=("onnx","s02"),default="onnx")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--scan",action="store_true")
    p.add_argument("--dense",action="store_true",help="compare 280/320 ms scan intervals with Gate42")
    p.add_argument("--r1-replay", type=Path, help="optional host SDK on the same raw PCM")
    p.add_argument("--correct",type=float,action="append",default=[])
    p.add_argument("--scan-soft", nargs=2, type=float, action="append", default=[],
                   help="try independent soft verification thresholds for both words")
    p.add_argument("--cache",type=Path,help="frozen score cache for the identical stream")
    a = p.parse_args()
    if a.shard is not None and a.suite!="human":
        p.error("sharding is for human holdout only")
    if a.output.exists():
        p.error("fresh output required")
    torch.set_num_threads(1)
    gate, heads = [json.loads(f.read_text()) for f in (a.gate,a.heads)]
    graph = a.model.read_bytes()
    if not gate["graph"]==heads["graph"]==sha256(graph).hexdigest() or gate["sources"]!=heads["sources"]:
        raise ValueError("inconsistent heads")
    net = npu_ptq.session(graph)
    verify = verifier(a.package,a.engine,detailed=True)
    frozen = json.loads(a.cache.read_text()) if a.cache else None
    if frozen and (frozen["engine"]!=a.engine or frozen["heads"]!=sha256(a.heads.read_bytes()).hexdigest()):
        raise ValueError("wrong score cache")
    if a.dry_run:
        return
    report = {}
    for name,raw,spans,names in streams(a.suite,a.shard):
        w,ph,x = primary(net,raw)
        new = predict(heads["primary"],x)
        busy = set()
        base = list(joint(w,ph,.40,gate,.35,True,busy))
        cache = {}
        if frozen:
            source = frozen["results"][name]
            if source["pcm"]!=sha256(raw).hexdigest():
                raise ValueError("PCM drift")
            cache = {int(k):v for k,v in source["scores"].items()}
        def check(end):
            if end not in cache:
                stop=(end+1)*1280
                logits,ids,values = verify(raw[max(0,stop-77280):stop],0)
                hard = [float(values[-20:][ids[-20:]==k].max(initial=0)) for k in (1,2)]
                cache[end]=(hard,predict(heads["secondary"],secondary(logits)).tolist())
            return cache[end]
        runs = {}
        if a.r1_replay:
            r = replay_r1(a.r1_replay,raw,spans,names)
            runs["r1"]=r
            print(name,"r1",r["hits"],r["false_events"],r["wrong_multiple"],flush=True)
        for mode,first,soft,search in [
                ("base",None,False,False),("first",new,False,False),
                ("second",None,True,False),("both",new,True,False),
                ("independent",None,False,True),("all",new,True,True)]:
            r = evaluate(raw,spans,names,base,first,check,soft,search,busy)
            runs[mode]=r
            print(name,mode,r["hits"],r["false_events"],r["wrong_multiple"],r["checks"],flush=True)
        for pair in a.scan_soft:
            if not all(0 <= v <= 1 for v in pair):
                p.error("scan thresholds must be in [0,1]")
            key = "scan-soft-" + "-".join(map(str,pair))
            r = evaluate(raw,spans,names,base,new,check,True,True,busy,scan_soft=pair)
            runs[key] = r
            print(name,key,r["hits"],r["false_events"],r["wrong_multiple"],flush=True)
            for c in a.correct:
                if not 0 < c <= 1:
                    p.error("correction score must be in (0,1]")
                r = evaluate(raw,spans,names,base,new,check,True,True,busy,
                             scan_soft=pair,correction=c)
                runs[f"{key}-correct-{c}"]=r
                print(name,"correct",c,r["hits"],r["false_events"],r["wrong_multiple"],flush=True)
        if a.dense:
            for key,dense in (("gate42",False),("dense",True)):
                r=evaluate(raw,spans,names,base,new,check,True,True,busy,
                           scan_soft=(.75,.75),correction=.6,dense=dense)
                runs[key]=r
                print(name,key,r["hits"],r["false_events"],r["wrong_multiple"],r["checks"],flush=True)
        if a.scan:
            for v in (.15,.25,.35,.45,.55,.65,.75,.85):
                runs[f"first{v}"]=evaluate(raw,spans,names,base,new,check,False,False,busy,limit=v)
                runs[f"second{v}"]=evaluate(raw,spans,names,base,None,check,True,False,busy,cutoff=v)
                runs[f"search{v}"]=evaluate(raw,spans,names,base,None,check,False,True,busy,repeat=v)
        report[name]=dict(pcm=sha256(raw).hexdigest(),runs=runs,scores=cache)
    with a.output.open("x") as f:
        json.dump(dict(engine=a.engine,heads=sha256(a.heads.read_bytes()).hexdigest(),
                       results=report),f,allow_nan=False)


if __name__=="__main__":
    main()
