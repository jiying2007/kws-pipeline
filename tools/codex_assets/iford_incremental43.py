"""Research-only incremental FSMN. Use the last projection cache as an embedding."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets import iford_stream_s02 as s02, iford_heads41 as heads
from tools.codex_assets.iford_joint37 import inputs, bench, ROOT
from tools.codex_assets.iford_verify import Window

IMAGE = ROOT/"build/iford-model17-rFgxJhw5/stream2/stream.img"
LIB = ROOT/"build/iford-acoustic28/research/both28.so"
DIGEST = "1a5197e6ca029fc14ef984a76e96ef72f9c0cb270dc6c3b1321c02fce4b17bbc"
L5_DIGEST = "03c5f1833348d027c823dd5543cdc641706d1f751c15ff9e54195c42cafadba0"
IDS = [0,1027,1401,1462,2093]


def posterior(logits):
    if logits.ndim!=2 or logits.shape[1]!=2601 or not np.isfinite(logits).all():
        raise ValueError("invalid FSMN logits")
    return torch.from_numpy(logits).softmax(1).numpy()[:,IDS]


def runners(window, offline, *, image=IMAGE, digest=DIGEST, soc_initialized=False):
    graph=s02.stream.model.export(window.raw,chunk=10)
    net=s02.npu_ptq.session(graph)
    def fp(x,cache):
        feed={name:v.transpose(0,3,1,2) for name,v in
              zip(("features","state0","state1","state2","state3"),[x,*cache])}
        return [v.transpose(0,2,3,1) for v in net.run(None,feed)]
    if not offline:
        return fp,None
    import calibrator_custom as sdk
    if sha256(image.read_bytes()).hexdigest()!=digest:
        raise ValueError("wrong stream image")
    if not soc_initialized:
        sdk.set_soc_version("iford")
    engine=sdk.offline_simulator(str(image),input_config=str(s02.CONFIG),show_log=False)
    s02.check_ports(engine)
    return fp,lambda x,c:s02.invoke(engine,[x,*c])


def stream(run,x):
    cache=[np.zeros(s02.CACHE,np.float32) for _ in range(4)]
    history=np.zeros((4,128),np.float32)
    # Never advance a live cache with fake EOF padding.
    for i in range(0,len(x)-9,10):
        y,*cache=run(x[None,None,i:i+10],cache)
        history[:-1]=history[1:]
        history[-1]=cache[3][0,0,-10:].mean(0)
        yield i+10,y[0,0],history.flatten()


def collect(window,run,raw):
    rows=[]
    x=s02.stream.features(window,raw)
    for n,y,h in stream(run,x):
        # Event delivery is at the end of the enclosing 40 ms block.
        rows.append(((720+480*(n-1)-1)//640,posterior(y),h))
    return rows


def train(window,run,out,*,augmented=False):
    groups,_=heads.npu_pair.corpus(ROOT/"build/data-publish/kws-data-20260930")
    rows=groups["train"]+heads.iford_voices.rows(groups,True)
    rng=np.random.default_rng(43)
    samples,labels=[],[]
    digest=sha256()
    for _,_,raw,k,_ in rows:
        digest.update(sha256(raw).digest())
        x=np.frombuffer(raw,"<i2").astype(float)
        nz=np.flatnonzero(abs(x)>.08*abs(x).max())
        if not len(nz):
            continue
        for view,gain in enumerate((1.,.32,.11,.23,.15,.45) if augmented else (1.,.32,.11)):
            delay=int(rng.integers(0,4800))
            speech=x*gain
            end=nz[-1]
            if view>=3:
                # Keep a minimum amplitude even on weak inner syllables.
                rate=(.84,1.18,1.04)[view-3]
                speech=np.interp(np.arange(0,len(x),rate),np.arange(len(x)),speech)
                end=round(end/rate)
                width=min(len(speech),3200)
                center=(nz[0]+rng.uniform(.22,.78)*(nz[-1]-nz[0]))/rate
                start=int(np.clip(center-width/2,0,len(speech)-width))
                speech[start:start+width]*=1-rng.uniform(.5,.9)*np.hanning(width)
            z=np.pad(speech,(delay,14400))
            if gain<1:
                z[550:]+=z[:-550]*.18
                z+=rng.normal(0,35,len(z))
            if view>=3:
                z[1100:]+=z[:-1100]*.12
                z+=rng.normal(0,90,len(z))
            audio=np.rint(z).clip(-32768,32767).astype("<i2").tobytes()
            for block,_,h in collect(window,run,audio):
                delta=block*640-(end+delay)
                if not k or delta < -9600 or 800<=delta<=9400:
                    labels.append(k if delta>=800 else 0)
                    samples.append(h)
    model=heads.fit(samples,labels,43)
    print("train",len(rows),np.bincount(labels),flush=True)
    with (out/"classifier.json").open("x") as f:
        json.dump(dict(model=model,sources=digest.hexdigest(),image=DIGEST,
                       augmented=augmented,counts=np.bincount(labels).tolist()),f,allow_nan=False)
    with (out/"classifier43.h").open("x") as f:
        for i,a in enumerate(model):
            vals=",".join(float(v).hex()+"f" for v in np.asarray(a).flatten())
            f.write("static const float cls43_"+str(i)+"[]={"+vals+"};\n")


def probe(window,fp,run,out):
    from tools.codex_assets.iford_cascade import speech_probes
    clips=list(speech_probes(training=True))
    fixture=[]
    for word in (1,2):
        pcm=next(raw for name,k,raw in clips if k==word and "_180_0" in name)
        pcm=(pcm+bytes(77280))[:77280]
        fixture.append(pcm)
        x,n=window.features(pcm)
        z=s02.stream.features(window,pcm)
        np.testing.assert_array_equal(x[0,0],z)
        full=posterior(window.reference(pcm,n).astype(np.float32))
        a,b=[posterior(np.concatenate([row[1] for row in stream(r,z)])) for r in (fp,run)]
        print("probe",word,"C vs ONNX",abs(full-a).max(),"ONNX vs S02",abs(a-b).max(),
              "MAE",abs(a-b).mean(),flush=True)
        np.savez(out/f"probe{word}.npz",reference=full,onnx=a,s02=b,features=z)
    with (out/"synthetic.pcm").open("xb") as f:
        f.write(b"".join(fixture))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--task",choices=("train","probe","mixed","repeat","speech","transfer","playback"),required=True)
    p.add_argument("--fp",action="store_true")
    p.add_argument("--l5",type=Path,help="digest-bound Gate44 L5 offline image")
    p.add_argument("--candidate-digest",help="explicit alternative S02 digest with --l5")
    p.add_argument("--augment",action="store_true",help="extra weak syllable and tempo views for training")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    if a.augment and a.task!="train":
        p.error("--augment requires train")
    if a.fp and a.task=="probe":
        p.error("probe needs S02")
    torch.set_num_threads(1)
    w=Window(a.package,LIB)
    if a.l5 and (a.fp or a.task=="train"):
        p.error("--l5 requires offline simulation")
    if a.candidate_digest and not a.l5:
        p.error("candidate digest needs --l5")
    digest = (a.candidate_digest or L5_DIGEST) if a.l5 else DIGEST
    fp,sim=runners(w,not a.fp and a.task!="train",
                   image=a.l5.resolve() if a.l5 else IMAGE,digest=digest)
    if a.dry_run:
        return
    if a.task=="train":
        return train(w,fp,a.out,augmented=a.augment)
    if a.task=="probe":
        return probe(w,fp,sim,a.out)
    for name,raw,spans,names in inputs(a.task):
        path=a.out/(( "fp-" if a.fp else "s02-")+name+".npz")
        if path.exists():
            raise FileExistsError(path)
        rows=collect(w,fp if a.fp else sim,raw)
        t,q,h=map(np.asarray,zip(*rows))
        np.savez(path,t=t,q=q,h=h,pcm=sha256(raw).hexdigest(),spans=json.dumps(spans),names=json.dumps(names),
                 engine="fp" if a.fp else digest)
        print(name,len(rows),flush=True)


if __name__=="__main__":
    main()
