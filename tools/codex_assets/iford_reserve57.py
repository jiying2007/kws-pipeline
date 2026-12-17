"""Fixed held-out synthesis variants. Never use them for training or calibration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_chain56 import r,inc,features,BUILD
from tools.codex_assets.iford_s02_56 import simulator,infer,IMAGES


def reserve():
    bench = r.old.bench.r
    samples = list(bench.c.speech_probes(reserve57=True))
    train = json.loads((BUILD/"iford-teacher32/targets/teachers.json").read_text())["pcm"]
    if len(samples)!=40 or any(sha256(x).hexdigest() in train for _,_,x in samples):
        raise ValueError("unexpected synthesis or training collision")
    rows = []
    for i,(name,k,pcm) in enumerate(samples):
        x = np.frombuffer(pcm,"<i2").astype(float)
        if k and i%2:
            bg = np.frombuffer(samples[i//10*10+4][2],"<i2").astype(float)
            bg = np.resize(bg,len(x))
            x += bg*np.linalg.norm(x)/np.linalg.norm(bg)/3.16227766
            x *= .25
        rows.append((name,k,x.round().clip(-32768,32767).astype("<i2").tobytes()))
    raw,spans = bench.pack(rows)
    raw += bytes(bench.TAIL*bench.BLOCK)
    return raw,spans,[v[0] for v in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--mode",choices=["stream","old","candidate"],required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    raw,spans,names = reserve()
    info = dict(pcm=sha256(raw).hexdigest(),spans=spans,names=names)
    print(len(raw)//1280,info["pcm"],flush=True)
    if a.dry_run:
        return
    if a.mode=="stream":
        window = inc.Window(a.package,inc.LIB)
        _,run = inc.runners(window,True,image=r.L5/"L5/stream.img",digest=inc.L5_DIGEST)
        t,q,h = map(np.asarray,zip(*inc.collect(window,run,raw)))
        inputs = dict(t=t,q=q,h=h)
        info["image"] = inc.L5_DIGEST
    else:
        if a.mode=="candidate":
            import calibrator_custom as sdk
            sdk.set_soc_version("iford")
            image = a.root/"word35.img"
            info["image"] = sha256(image.read_bytes()).hexdigest()
            net = sdk.offline_simulator(str(image),input_config=str(r.ROOT/"configs/research/iford-word.ini"),
                                        show_log=False)
        else:
            net = simulator("old")
            info["image"] = IMAGES["old"][1]
        x = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768)
        inputs = dict(z=infer(net,x.numpy(),9))
    with (a.root/f"reserve-{a.mode}.npz").open("xb") as f:
        np.savez(f,info=json.dumps(info),**inputs)


if __name__=="__main__":
    main()
