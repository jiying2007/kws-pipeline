"""Run whole frozen S02 streams from cold state. Store only logits and trial metadata."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_eval55 import r,features,split_pairs,candidates,replay,summarize
from tools.codex_assets.iford_train55 import BUILD

IMAGES = {
    "old": (r.GRAPH.with_name("word35.img"),"a5bf9737a861ff152ddb5e863f8f9d6fef4f387e1b8723a9688004e5bb75d4df",9),
    "dual": (BUILD/"iford-gate55/word55.img","aa5b14d68be282d0092bed23122ca63d3997542be2af8c1b65e3d96f85ba4752",11),
}
NAMES = ("repeat","clean","overlap","background","speech","transfer","mixed")


def simulator(key):
    import calibrator_custom as sdk
    sdk.set_soc_version("iford")
    image,digest,_ = IMAGES[key]
    if sha256(image.read_bytes()).hexdigest()!=digest:
        raise ValueError("unrecognized S02 image")
    return sdk.offline_simulator(str(image),input_config=str(r.ROOT/"configs/research/iford-word.ini"),
                                 show_log=False)


def infer(net,x,width):
    if x.shape[1:]!=(32,) or not len(x) or len(x)%2:
        raise ValueError("invalid frames")
    state = np.zeros((1,1,126,64),np.float32)
    z = np.empty((len(x),width),np.float32)
    for i in range(0,len(x),2):
        net.set_input(0,x[i:i+2][None,None].copy())
        net.set_input(1,state)
        net.invoke()
        frames = net.get_output(0)
        state = net.get_output(1).copy()
        if frames.shape!=(1,1,2,width) or state.shape!=(1,1,126,64):
            raise ValueError("S02 port mismatch")
        z[i:i+2] = frames[0,0]
        if (i+2)%2000==0:
            print((i+2)//2,"/",len(x)//2,flush=True)
    if not np.isfinite(z).all() or not np.isfinite(state).all():
        raise ValueError("nonfinite S02 output")
    return z


def fetch(suite):
    if suite in ("speech","transfer"):
        with ProcessPoolExecutor(1,mp_context=get_context("spawn")) as worker:
            return worker.submit(r.old.load_suite,suite).result(timeout=120)
    return r.old.inputs(suite)


def capture(args):
    key = args.image
    net = simulator(key)
    for suite in (("mixed",) if args.mixed else ("repeat","playback","speech","transfer")):
        for name,raw,spans,names in fetch(suite):
            with np.load(BUILD/f"iford-gate45/{name}.npz") as ref:
                if (sha256(raw).hexdigest()!=str(ref["pcm"]) or
                    json.loads(json.dumps(spans))!=json.loads(str(ref["spans"]))):
                    raise ValueError("PCM or trial drift")
            if args.dry_run:
                continue
            dest = args.root/f"{key}-{name}.npz"
            if dest.exists():
                raise FileExistsError(dest)
            x = features(torch.frombuffer(bytearray(bytes(160)+raw+bytes(-len(raw)%1280)),
                                          dtype=torch.int16).float()/32768).numpy()
            print(key,name,len(x)//2,flush=True)
            z = infer(net,x,IMAGES[key][2])
            with dest.open("xb") as f:
                np.savez(f,z=z,pcm=sha256(raw).hexdigest(),image=IMAGES[key][1],
                         features=sha256(x.tobytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--image",choices=IMAGES,required=True)
    p.add_argument("--mixed",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    capture(args)


if __name__=="__main__":
    main()
