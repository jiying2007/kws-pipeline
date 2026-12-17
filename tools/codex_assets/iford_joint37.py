"""Compare whole-word and syllable-assisted cascades on identical continuous inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets.iford_stream35 import bench, candidates, decide, npu_ptq, playback, propose, verifier


def prioritized(extra, floor, started=None):
    """A provisional trigger may be replaced until its 240 ms confirmation."""
    pending = None
    for frame, word, score in extra:
        if pending is not None:
            if (word != pending[1] and pending[2] < floor <= score
                    and frame//2 <= pending[0]//2+6):
                pending = (frame, word, score)
                if started is not None:
                    started.append(frame)
                continue
            if frame < pending[0]+30:
                continue
            yield pending
        pending = frame, word, score
        if started is not None:
            started.append(frame)
    if pending is not None:
        yield pending


def joint(words, phones, floor, gate=None, first_floor=None, priority=False, busy=None):
    """Only add verification requests. Never promote phone evidence to direct hits."""
    primary = candidates(words)
    if floor is None:
        yield from propose(primary,.5,6)
        return
    import numpy as np
    if gate is None:
        paths = bench.ordered_scores(phones)
        support = np.minimum(words[:-1,1:],words[1:,1:])
        score = np.sqrt(paths[1:]*support)
    else:
        from tools.codex_assets.iford_confidence38 import evidence,scores
        raw = scores(evidence(words,phones),gate)
        score = 1/(1+np.exp(-np.clip(raw,-40,40)))
    required = floor if first_floor is None else np.where(score.argmax(1)==0, first_floor, floor)
    extra = [(int(i)+1,int(score[i].argmax())+1,float(score[i].max()))
             for i in np.flatnonzero(score.max(axis=1)>=required)]
    if priority:
        started = []
        extra = list(prioritized(extra, floor, started))
        if busy is not None:
            # A cancelled reservation still occupied the shared frontend.
            main = [start for start,_,_,_ in propose(primary,.5,6)]
            for frame in started:
                t = frame//2
                if not any(t-14<=j<=t for j in main):
                    busy.update(range(t,t+7))
            for t in main:
                busy.update(range(t,t+7))
    yield from proposals(primary,extra)


def proposals(primary, extra):
    """Weak evidence has its own timer. A primary onset cancels pending rescues."""
    from bisect import bisect_right
    main = list(propose(primary,.5,6))
    starts = [row[0] for row in main]
    rescue = []
    for start,end,w,_ in propose(extra,0.,6):
        pos = bisect_right(starts,end)
        if pos and starts[pos-1]+15>start:
            continue
        rescue.append((start,end,w,-1.))
    yield from sorted(main+rescue)


def inputs(suite):
    if suite=="playback":
        for name,raw,slots in playback():
            raw += bytes(18*1280)
            lo,hi,w,d = slots[-1]
            slots[-1] = lo,hi+18,w,d
            yield name,raw,slots,[""]*len(slots)
    else:
        yield suite,*bench.inputs(suite,ROOT/"build/iford-audit29")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package",type=Path,required=True)
    ap.add_argument("--model",type=Path,nargs="+",required=True)
    ap.add_argument("--suite",choices=("mixed","speech","repeat","transfer","playback"),required=True)
    ap.add_argument("--engine",choices=("s02","onnx"),default="onnx")
    ap.add_argument("--floor",type=float,nargs="*",default=[])
    ap.add_argument("--first-floor",type=float,help="override only when the first word wins")
    ap.add_argument("--priority",action="store_true",help="other word can preempt provisional rescue")
    ap.add_argument("--gate",type=Path,nargs="+",help="trained gates keyed by QDQ model SHA256")
    ap.add_argument("--recheck",action="store_true",help="reverify the same word after an accepted rescue")
    ap.add_argument("--recheck-blocks",type=int,choices=(25,30),default=25)
    ap.add_argument("--scan",action="store_true",help="compare conditional verification bands without changing devices")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--dry-run",action="store_true")
    a = ap.parse_args()
    if a.priority and (a.first_floor is None or not a.floor or a.first_floor>=min(a.floor)):
        ap.error("priority requires a lower first-floor")
    if a.first_floor is not None and (not a.gate or not 0<a.first_floor<1):
        ap.error("first-floor requires trained gates and a valid probability")
    if a.recheck and (not a.gate or a.scan):
        ap.error("recheck requires trained gates and fixed direct thresholds")
    if a.output.exists() or any(not 0<f<1 for f in a.floor):
        ap.error("fresh output and valid probabilities required")
    import numpy as np
    import torch
    from frontend import features
    torch.set_num_threads(1)
    engines = {}
    for model in a.model:
        graph = model.read_bytes()
        engines[sha256(graph).hexdigest()] = npu_ptq.session(graph)
    gates = {}
    for path in a.gate or []:
        gate = json.loads(path.read_text())
        gates[gate["graph"]] = gate
    if a.gate and (set(gates)!=set(engines) or len(gates)!=len(a.gate) or not a.floor):
        ap.error("each model requires exactly one matching gate and a threshold")
    if a.dry_run:
        return
    verify = verifier(a.package,a.engine)
    result = {}
    for suite,raw,slots,names in inputs(a.suite):
        cache = {}
        x = features(torch.frombuffer(bytearray(bytes(160)+raw+bytes(-len(raw)%1280)),
                                      dtype=torch.int16).float()/32768).numpy()
        result[suite] = dict(pcm=sha256(raw).hexdigest(),models={})
        for digest,engine in engines.items():
            history = np.zeros(engine.get_inputs()[1].shape,np.float32)
            values = []
            for i in range(0,len(x),2):
                out,history = engine.run(None,dict(features=x[i:i+2].T[None,:,None,:],history=history))
                values.append(out[0,:,0].T)
            z = torch.from_numpy(np.concatenate(values))
            if z.shape!=(len(x),9) or not torch.isfinite(z).all():
                raise ValueError("bad logits")
            words,phones = [t.softmax(1).numpy() for t in (z[:,:3],z[:,3:])]
            runs = result[suite]["models"][digest] = {}
            for floor in [None,*a.floor]:
                rows = []
                until = [0,0,0]
                forced = []
                for start,end,w,peak in joint(words,phones,floor,gates.get(digest),a.first_floor,a.priority):
                    stop = (end+1)*1280
                    if stop>len(raw):
                        break
                    score = 0
                    rescue = peak<0
                    if a.recheck and not rescue and end<=until[w]:
                        peak = -1.
                        forced.append([end,w])
                    if peak<((.8,.75) if a.scan else (.5,.7))[w-1]:
                        if (end,w) not in cache:
                            cache[end,w] = verify(raw[max(0,stop-77280):stop],w)
                        score = cache[end,w]
                    if a.recheck and rescue and score>=(.60 if w==1 else .50):
                        until[w] = end+a.recheck_blocks
                    rows.append([start,end,w,float(peak),score])
                events = decide(rows,[.5,.7])
                stats = bench.summary(events,slots,names)
                stats.update(proposals=len(rows),checks=sum(p<(.5,.7)[w-1] for _,_,w,p,_ in rows),events=events)
                if a.recheck:
                    stats["rechecked"] = forced
                if a.scan:
                    stats["bands"] = {}
                    for first in (50,55,56,57,58,59,60,65,70,75,80):
                        for second in (65,66,67,68,69,70,75):
                            limits = [first/100,second/100]
                            other = bench.summary(decide(rows,limits),slots,names)
                            other["checks"] = sum(p<limits[w-1] for _,_,w,p,_ in rows)
                            stats["bands"][f"{first}-{second}"] = other
                key = str(floor) if floor is None or a.first_floor is None else f"{a.first_floor}/{floor}"
                runs[key] = stats
                print(suite,digest[:7],key,stats["hits"],stats["false_events"],stats["checks"],flush=True)
    with a.output.open("x") as f:
        json.dump(dict(engine=a.engine,results=result,gates=gates,priority=a.priority,
                       recheck_blocks=a.recheck_blocks if a.recheck else 0),f,allow_nan=False)


if __name__=="__main__":
    main()
