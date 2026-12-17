"""Replay the same ordered PCM clips through reset and continuous PCR02 paths."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import iford_cascade as c

BLOCK = 1280
TAIL = 18  # replay_suite adds 720 ms and rounds up to one 40 ms block


def level_probe(pcm, target):
    """Experimental local gain on completed 40 ms blocks. No future blocks."""
    import numpy as np
    if len(pcm)%BLOCK or not 0<target<=8192:
        raise ValueError("invalid gain input")
    frames = np.frombuffer(pcm,"<i2").reshape(-1,640).astype(np.float32)
    peak = 0.
    prior = 1.
    for frame in frames:
        peak = max(.96*peak,float(np.sqrt(np.mean(frame**2))))
        gain = min(6.,max(1.,target/max(1.,peak)))
        # Avoid boosting the quiet input floor during pauses.
        gain = 1.+(gain-1.)*min(1.,max(0.,(peak-120.)/280.))
        ceiling = 32000./max(1.,float(np.max(np.abs(frame))))
        frame *= np.minimum(np.linspace(prior,gain,640),ceiling)
        prior = min(gain,ceiling)
    return np.rint(frames).astype("<i2").tobytes()


def pause_cuts(pcm, floor=180, minimum=12):
    """Detect onsets from completed PCM blocks, never from clip labels."""
    import numpy as np
    if len(pcm)%BLOCK or minimum<=0 or floor<0:
        raise ValueError("invalid pause detector")
    x=np.frombuffer(pcm,"<i2").reshape(-1,640).astype(np.float32)
    quiet=0
    cuts=[]
    for i, power in enumerate(np.mean(x*x,axis=1)):
        if power<=floor**2:
            quiet+=1
        else:
            if quiet>=minimum:
                cuts.append(2*i)
            quiet=0
    return cuts


def pack(samples):
    parts, spans = [], []
    cursor = 0
    for _, label, pcm in samples:
        if len(pcm)%2 or not pcm:
            raise ValueError("expected nonempty mono signed PCM16")
        padded = pcm + bytes((-len(pcm))%BLOCK + TAIL*BLOCK)
        end = cursor+len(padded)//BLOCK
        spans.append((cursor,end,label,sha256(pcm).hexdigest()))
        parts.append(padded)
        cursor = end
    if not spans:
        raise ValueError("empty suite")
    return b"".join(parts)[:-TAIL*BLOCK], spans


def split(row, spans):
    if len(row["hit_blocks"])!=len(row["events"]):
        raise ValueError("inconsistent event times")
    blocks = row["hit_blocks"]+row["confirm_blocks"]
    if any(i<0 or i>=spans[-1][1] for i in blocks):
        raise ValueError("event beyond stream")
    pairs = list(zip(row["hit_blocks"],row["events"]))
    return [dict(label=k,pcm=digest,
                 events=[word for i,word in pairs if start<=i<end],
                 checks=sum(start<=i<end for i in row["confirm_blocks"]))
            for start,end,k,digest in spans]


def metrics(rows):
    positive = [r for r in rows if r["label"]>0]
    result = c.summarize(rows)
    result.update(checks=sum(r["checks"] for r in rows),
                  no_activity=sum(not r["checks"] and not r["events"] for r in positive),
                  wrong_or_multiple=sum(bool(r["events"]) and r["events"]!=[r["label"]] for r in positive))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("package","bundle"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--suite",choices=["transfer","repeat","mixed","speech","holdout","voices","human"],required=True)
    p.add_argument("--per-speaker",type=int,default=20,help="HI-MIA-CW clips per speaker, zero for all")
    p.add_argument("--output",type=Path)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--gain-probe",type=int,choices=[3000,6000],
                   help="additional continuous controls, skip periodic and phase tests")
    p.add_argument("--history-probe",action="store_true",
                   help="isolate recurrent history with known clip boundaries, offline only")
    p.add_argument("--pause-probe",action="store_true",
                   help="restart only the student on detected pauses")
    p.add_argument("--ipu-prefix",type=int,help="check the first N joined clips with both S02 images")
    p.add_argument("--candidate",type=Path,help="experimental six-class QDQ directory for paired replay")
    p.add_argument("--gapless",action="store_true",help="speech negatives only, no padding between utterances")
    args = p.parse_args()
    if not args.dry_run and (not args.output or args.output.exists()):
        p.error("fresh --output required")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    suite = args.suite
    if args.gapless and (suite!="speech" or not args.pause_probe):
        p.error("--gapless requires --suite speech --pause-probe")
    experimental=sum(map(bool,(args.gain_probe,args.history_probe,args.pause_probe,args.ipu_prefix,args.candidate)))
    if args.ipu_prefix is not None and args.ipu_prefix<1:
        p.error("positive prefix required")
    if (suite=="human" and experimental) or experimental>1:
        p.error("choose one experiment only")
    if suite=="human":
        from tools.codex_assets.pcr02_r1_stress import load
        groups, pcm = load(ROOT/"build/himia-hardneg-20260928")
        samples = []
        for i, keys in enumerate(groups.values()):
            count = args.per_speaker or len(keys)
            if not 0<count<=len(keys):
                p.error("invalid clips per speaker")
            selected = [keys[j*len(keys)//count] for j in range(count)]
            samples.append((str(i),0,b"".join(pcm[k] for k in selected)))
        del pcm
    elif suite in ("repeat","mixed"):
        samples = list(getattr(c,suite+"_probes")(c.stress.evaluation.probes()))
    else:
        samples = list(c.speech_probes(transfer=suite=="transfer",extra=suite=="voices",
                                       holdout=suite=="holdout"))
    if args.ipu_prefix:
        if args.ipu_prefix>len(samples):
            p.error("prefix exceeds suite")
        samples=samples[:args.ipu_prefix]
    raw, spans = pack(samples)
    if args.gapless:
        # Boundaries are aligned upwards to the block containing the next
        # clip. Only total false events are meaningful near a boundary.
        raw=b"".join(pcm for _,_,pcm in samples)
        spans=[]
        cursor=0
        for _,k,pcm in samples:
            start=(cursor+BLOCK-1)//BLOCK
            cursor+=len(pcm)
            spans.append((start,(cursor+BLOCK-1)//BLOCK,k,sha256(pcm).hexdigest()))
        raw+=bytes(-len(raw)%BLOCK)
        spans[-1]=(spans[-1][0],spans[-1][1]+TAIL,*spans[-1][2:])
    root = args.bundle
    lib, image = root/"both28.so", root/"fsmn.img"
    directory=args.candidate or root/"s0c"
    graph = c.student_graph(directory)
    if json.loads((directory/"pair.json").read_text())["recipe"]["strategy"]!="six":
        p.error("need a six-class graph")
    window = c.verify.Window(args.package,lib)
    bridge = c.stress.evaluation.pair.Bridge(c.stress.vote.R7/"bridge.so")
    report = dict(suite=suite,seconds=spans[-1][1]*.04,slots=spans,thresholds=[55,50,60,50],
                  graph=sha256(graph).hexdigest(),lib=sha256(lib.read_bytes()).hexdigest(),
                  image=sha256(image.read_bytes()).hexdigest(),results={})
    report["gapless"]=args.gapless
    if suite=="human":
        report.update(clips=args.per_speaker*len(samples) if args.per_speaker else
                      sum(map(len,groups.values())), speech_seconds=sum(len(x[2]) for x in samples)/32000)
    if args.ipu_prefix:
        model = c.student_image(root/"s0c",root/"s0c-ipu")
        report["first_image"]=sha256(model.read_bytes()).hexdigest()
    if args.dry_run:
        print(suite,len(samples),report["seconds"])
        return
    runner = c.stress.npu_ptq.session(graph)
    second = c.verify.simulator(image,True)
    first = lambda x: c.stress.npu_ptq.replay(runner,x)
    with tempfile.TemporaryDirectory() as temp:
        def run(name,clips,mode=0):
            a = SimpleNamespace(output=Path(temp)/(name+".json"),suite=suite,lib=lib,
                                thresholds=report["thresholds"],trace_onsets=False,strict=False,
                                first_image=None,student_ipu=None,float_student=False,capacity=None,
                                cases=None,image=image)
            c.replay_suite(a,window,bridge,clips,mode,first,second,graph,True)
            return json.loads(a.output.read_text())["rows"]

        if suite=="human":
            # One uninterrupted stream per speaker, no intra-speaker padding.
            speech = run("speakers",samples)
            report["results"]["speakers"] = [
                dict(events=r["events"],blocks=r["hit_blocks"],checks=len(r["confirm_blocks"]),
                     verified=[i in r["confirm_blocks"] for i in r["hit_blocks"]]) for r in speech]
            with args.output.open("x") as f:
                json.dump(report,f,allow_nan=False)
            return
        cold = run("reset",samples)
        base = [dict(label=r["label"],pcm=r["pcm"],events=r["events"],
                     checks=len(r["confirm_blocks"])) for r in cold]
        if [r["pcm"] for r in base]!=[s[3] for s in spans]:
            raise ValueError("clip order drift")
        def record(name,rows,reference):
            report["results"][name] = dict(metrics=metrics(rows),rows=rows,
                                            delta=c.delta(reference,rows))
            print(name,metrics(rows),flush=True)
        record("reset",base,base)
        def stream(name,pcm,mode=0):
            row, = run(name,[(name,0,pcm)],mode)
            return split(row,spans)
        live = stream("continuous",raw)
        record("continuous",live,base)
        if args.candidate:
            attenuated = np.rint(np.frombuffer(raw,"<i2")*.25).astype("<i2").tobytes()
            record("quarter_gain",stream("gain",attenuated),live)
            with args.output.open("x") as f:
                json.dump(report,f,allow_nan=False)
            return
        if args.ipu_prefix:
            import calibrator_custom as sdk
            engine = sdk.offline_simulator(str(model.resolve()),
                         input_config=str(c.stress.evaluation.npu_iford.CONFIG),show_log=False)
            def first(x):
                state=np.zeros((1,1,254,64),np.float32)
                outputs=[]
                for v,n in c.stress.evaluation.npu_iford.frames(x,11):
                    engine.set_input(0,v)
                    engine.set_input(1,state)
                    engine.invoke()
                    outputs.append(engine.get_output(0).copy()[0,0,:n])
                    state=engine.get_output(1).copy()
                    if not np.isfinite(state).all():
                        raise ValueError("nonfinite state")
                return np.concatenate(outputs)
            record("dual_s02",stream("dual_s02",raw),live)
            with args.output.open("x") as f:
                json.dump(report,f,allow_nan=False)
            return
        if args.pause_probe:
            normal = first
            def restart_on_pause(x):
                cuts = pause_cuts(raw)
                report["cuts"]=len(cuts)
                return np.concatenate([normal(part) for part in np.split(x,cuts)])
            first = restart_on_pause
            record("pause",stream("pause",raw),live)
            record("pause_verify",stream("pause_verify",raw,1),live)
            first = normal
            record("verify",stream("verify",raw,1),live)
            with args.output.open("x") as f:
                json.dump(report,f,allow_nan=False)
            return
        if args.history_probe:
            normal = first
            def restart(x):
                # Keep one continuous PCM, feature, decoder and verifier timeline.
                # Only the first network restarts at known clip boundaries.
                parts = [normal(x[2*a:2*b]) for a,b,_,_ in spans]
                return np.concatenate(parts)
            first = restart
            record("known_boundary",stream("known_boundary",raw),live)
            first = normal
            warm = run("warm",[(name,k,bytes(150*BLOCK)+clip) for name,k,clip in samples])
            record("warm_silence",[dict(label=r["label"],pcm=span[3],events=r["events"],
                    checks=len(r["confirm_blocks"])) for r,span in zip(warm,spans)],base)
            with args.output.open("x") as f:
                json.dump(report,f,allow_nan=False)
            return
        if args.gain_probe:
            report["gain_target"]=args.gain_probe
            record("boost",stream("boost",level_probe(raw,args.gain_probe)),live)
            attenuated = np.rint(np.frombuffer(raw,"<i2")*.25).astype("<i2").tobytes()
            quiet=stream("quiet",attenuated)
            record("quarter_gain",quiet,live)
            record("restored",stream("restored",level_probe(attenuated,args.gain_probe)),quiet)
            with args.output.open("x") as f:
                json.dump(report,f,allow_nan=False)
            return
        # Shift by 10 ms without cutting speech or moving the boundaries
        # between slots. The final slot receives one extra padded block.
        shifted=bytes(320)+raw+bytes(BLOCK-320)
        shifted_spans=spans[:-1]+[(spans[-1][0],spans[-1][1]+1,*spans[-1][2:])]
        row,=run("phase",[("phase",0,shifted)])
        phase=split(row,shifted_spans)
        record("phase",phase,live)
        attenuated = np.rint(np.frombuffer(raw,"<i2")*.25).astype("<i2").tobytes()
        record("quarter_gain",stream("gain",attenuated),live)
        record("periodic",stream("periodic",raw,3),live)
    with args.output.open("x") as f:
        json.dump(report,f,allow_nan=False)


if __name__ == "__main__":
    main()
