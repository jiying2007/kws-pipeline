"""Independent S02 workers with full finite receptive-field pre-roll and overlap checks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_chain56 import REF,r,features,fetch,NAMES
from tools.codex_assets.iford_s02_56 import infer

IMAGE = "0b45ff161bcbbc031903e3d3ba01e012f2ebc2dc49fafa244d0aedfaed1e95bc"
PARTS = 4


def bounds(n,part):
    if not 0<=part<PARTS or n<4*80:
        raise ValueError("bad split")
    start,end = n*part//PARTS,n*(part+1)//PARTS
    return max(0,start-72),start,end


def merge(chunks,n):
    result = []
    if len(chunks)!=PARTS:
        raise ValueError("missing shard")
    for part,z in enumerate(chunks):
        lo,start,end = bounds(n,part)
        if z.shape!=(2*(end-lo),9) or not np.isfinite(z).all():
            raise ValueError("invalid shard")
        offset = (start-lo)*2
        if part:
            np.testing.assert_array_equal(result[-1][-16:],z[offset-16:offset])
        result.append(z[offset:])
    return np.concatenate(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--part",type=int,choices=range(PARTS),required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    image = a.root/"word35.img"
    if sha256(image.read_bytes()).hexdigest()!=IMAGE:
        raise ValueError("wrong candidate")
    import calibrator_custom as sdk
    sdk.set_soc_version("iford")
    net = sdk.offline_simulator(str(image),input_config=str(r.ROOT/"configs/research/iford-word.ini"),show_log=False)
    for suite in ("playback","repeat","transfer","speech","mixed"):
        for name,raw,spans,names in fetch(suite):
            with np.load(REF/f"{name}-0.npz") as src:
                info = json.loads(str(src["info"]))
            pcm = sha256(raw).hexdigest()
            if pcm!=info["pcm"] or name not in NAMES or len(raw)%1280:
                raise ValueError("unrecognised input")
            lo,start,end = bounds(len(raw)//1280,a.part)
            if a.dry_run:
                continue
            x = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768)
            z = infer(net,x[2*lo:2*end].numpy(),9)
            with (a.root/f"{name}-{a.part}.npz").open("xb") as f:
                np.savez(f,z=z,pcm=pcm,features=sha256(x.numpy().tobytes()).hexdigest(),image=IMAGE)
            print(name,start,end,flush=True)


if __name__=="__main__":
    main()
