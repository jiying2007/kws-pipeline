"""Causal event ablations using fixed Gate44B requests, QDQ primary and S02 caches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets import iford_pair44 as old, iford_temporal45 as temporal

ROOT = temporal.inc.ROOT
BASE = ROOT/"build/iford-gate43"
L5 = ROOT/"build/iford-gate44"
GRAPH = ROOT/"build/iford-cascade35/continuous/word31.qdq.onnx"


def prepare(out, *, traces=None, digest=old.L5_DIGEST):
    graph = GRAPH.read_bytes()
    if sha256(graph).hexdigest()!="b0957ad2981d6371d090438734137b25baedabcd751f14495bd208323db928b3":
        raise ValueError("unexpected primary")
    primary = old.npu_ptq.session(graph)
    head = json.loads((BASE/"classifier.json").read_text())["model"]
    for suite in ("repeat","mixed","speech","transfer","playback"):
        ref = json.loads((BASE/f"s02{suite}.json").read_text())["results"]
        if suite in ("speech","transfer"):
            with ProcessPoolExecutor(1,mp_context=get_context("spawn")) as worker:
                batch = worker.submit(old.load_suite,suite).result(timeout=90)
        else:
            batch = old.inputs(suite)
        for name, raw, spans, names in batch:
            d = np.load((traces or L5/"L5")/f"s02-{name}.npz")
            src = ref[name]
            if (str(d["engine"])!=digest or str(d["pcm"])!=src["pcm"] or
                    sha256(raw).hexdigest()!=src["pcm"]):
                raise ValueError("input mismatch")
            run = src["runs"]["gate42"]
            seq, word = old.scores(d["q"],d["h"],head)
            w = old.primary(primary,raw)[0]
            t = d["t"]
            paths = list(old.aligned(w,t,seq))
            windows = old.support(w,run["requests"],src["scores"])
            repeat = {b:k for b,k,x,y,z in old.corroborated(paths,windows) if x>=.45 and y>=.30 and z>=.50}
            repeat.update({b:k for b,k,x,y in paths if x>=.25 and y>=.55})
            pairs = np.minimum(w[:-1,1:],w[1:,1:])
            peaks = np.stack([pairs[max(0,2*b-31):2*b+1].max(0) for b in t])
            with (out/f"{name}.npz").open("xb") as f:
                np.savez(f,seq=seq,word=word,peaks=peaks,t=t,q=d["q"],h=d["h"],
                         spans=json.dumps(spans),names=json.dumps(names),pcm=d["pcm"],
                         fixed=json.dumps(run["events"]),rescue=json.dumps(list(repeat.items())),
                         engine=digest)
            print(name,flush=True)


def proposals(t,score,limits):
    k = score.argmax(1)
    thresholds = np.broadcast_to(limits,(2,))
    return {int(t[i]):int(k[i])+1 for i in np.flatnonzero(score.max(1)>=thresholds[k])}


def metrics(events,spans,names):
    r = old.bench.summary(events,spans,names)
    return [*r["hits"],r["false_events"],r["wrong_multiple"],r["near"],r["conversation"]]


def select(out, dry, *, frozen=None):
    models = [json.loads(((frozen or out)/n).read_text()) for n in ("control.json","continuous/seed2.json")]
    if any(m["teacher"]!=temporal.PIN for m in models):
        raise ValueError("teacher mismatch")
    ref = (json.loads((frozen/"selected.json").read_text()) if frozen else
           json.loads((L5/"triple.json").read_text())["0.45-0.30"])
    report = {}
    for name in ref:
        d = np.load(out/f"{name}.npz")
        seq, t = d["seq"], d["t"]
        base, rescue = [dict(json.loads(str(d[key]))) for key in ("fixed","rescue")]
        spans,names = [json.loads(str(d[key])) for key in ("spans","names")]
        stream = proposals(t,np.sqrt(seq*d["word"]),(.60,.70))
        a,b = [temporal.predict(m,d["q"],d["h"]) for m in models]
        extra = proposals(t,np.sqrt(d["peaks"]*a),.70)
        extra.update(proposals(t,b,.999))
        extra.update(proposals(t,seq,.70))
        extra.update(rescue)
        report[name] = metrics(old.combine(base,stream,extra),spans,names)
        print(name,ref[name],report[name])
    if frozen:
        return report
    if not dry:
        if any(any(x<y for x,y in zip(row[:2],ref[n][:2])) or
               any(x>y for x,y in zip(row[2:],ref[n][2:])) for n,row in report.items()):
            raise ValueError("regression")
        with (out/"selected.json").open("x") as f:
            json.dump(report,f)
        with (out/"weights45.h").open("x") as f:
            for i,model in enumerate(models):
                for j,arr in enumerate(model["weights"]):
                    values = ",".join(float(v).hex()+"f" for v in np.asarray(arr).flatten())
                    f.write(f"static const float t45_{i}_{j}[]={{"+values+"};\n")


def evaluate(out, models=None):
    models = models or out
    ref = json.loads((L5/"triple.json").read_text())["0.45-0.30"]
    report = {}
    for name in ref:
        d = np.load(out/f"{name}.npz")
        seq, peaks, times = d["seq"],d["peaks"],d["t"]
        base,rescue = [dict(json.loads(str(d[key]))) for key in ("fixed","rescue")]
        spans,names = [json.loads(str(d[key])) for key in ("spans","names")]
        stream = proposals(times,np.sqrt(seq*d["word"]),(.60,.70))
        def score(key, extra, retain=True):
            extra.update(rescue)
            result = old.combine(base,stream if retain else {},extra)
            report.setdefault(key,{})[name] = metrics(result,spans,names)
        score("base",{})
        if report["base"][name]!=ref[name]:
            raise ValueError(("baseline drift",name))
        for model in ("control","joint","seed2","seed3"):
            net = json.loads((models/(model+".json")).read_text())
            word = temporal.predict(net,d["q"],d["h"])
            score(model+"-replace",proposals(times,np.sqrt(seq*word),(.60,.70)),False)
            for kind, values in (("joint",np.sqrt(seq*word)),("word",word),
                                 ("primary",np.sqrt(peaks*word)),("both",np.cbrt(peaks*word*seq))):
                for floor in (.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.90,.95,.98,.99,.999):
                    score(f"{model}-{kind}-{floor}",proposals(times,values,floor))
        for floor in (.55,.60,.65,.70):
            score(f"independent-{floor}",proposals(times,seq,floor))
    for key,r in report.items():
        if all(all(a>=b for a,b in zip(v[:2],ref[k][:2])) and
               all(a<=b for a,b in zip(v[2:],ref[k][2:])) for k,v in r.items()) and r!=ref:
            print(key,*[v[:2] for v in r.values()])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--select",action="store_true")
    p.add_argument("--models",type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.select:
        return select(a.out,a.dry_run)
    if a.prepare:
        if not a.dry_run:
            prepare(a.out)
        return
    report = evaluate(a.out,a.models)
    if not a.dry_run:
        with ((a.models or a.out)/"comparison.json").open("x") as f:
            json.dump(report,f,allow_nan=False)


if __name__=="__main__":
    main()
