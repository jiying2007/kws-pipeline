"""Targeted S02 replay with a full receptive-field preroll, independent of field data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_eval55 import r,features,offline,split_pairs,candidates,replay
from tools.codex_assets.iford_train55 import BUILD


def clips():
    for name,ids in (("repeat",[18]),("mixed",[49,69,76,78,169,229])):
        for key,raw,spans,names in r.old.inputs(name):
            if key!=name:
                continue
            with np.load(BUILD/f"iford-gate45/{name}.npz") as ref:
                if sha256(raw).hexdigest()!=str(ref["pcm"]):
                    raise ValueError("PCM mismatch")
            for i in ids:
                start,end,label,_ = spans[i]
                lo = max(0,start-80)
                pcm = raw[lo*1280:end*1280]
                yield f"{name}-{i}",pcm,start-lo,label


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    import calibrator_custom as sdk
    sdk.set_soc_version("iford")
    folder = BUILD/"iford-cascade35/continuous" if args.baseline else args.root
    image = folder/"word35.img"
    net = sdk.offline_simulator(str(image),input_config=str(r.ROOT/"configs/research/iford-word.ini"),
                                show_log=False)
    cases = {}
    for name,raw,offset,label in clips():
        if args.dry_run:
            continue
        x = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768).numpy()
        z = offline(net,x)
        if len(z)!=len(raw)//640 or z.shape[1]!=(9 if args.baseline else 11):
            raise ValueError("invalid S02 output")
        pairs = candidates(z[:,:3].softmax(1).numpy()) if args.baseline else split_pairs(z)
        events = [(b-offset,k) for b,k in replay(pairs,(50,70)) if b>=offset]
        peaks = [max((float(p) for i,k,p in pairs if i//2>=offset and k==w),default=0.) for w in (1,2)]
        cases[name] = dict(pcm=sha256(raw).hexdigest(),label=label,events=events,peaks=peaks)
        print(name,label,events,peaks,flush=True)
    if not args.dry_run:
        if len(cases)!=7:
            raise ValueError("incomplete probe")
        with (args.root/("cases-old.json" if args.baseline else "cases-new.json")).open("x") as f:
            json.dump(dict(image=sha256(image.read_bytes()).hexdigest(),cases=cases),f,allow_nan=False)


if __name__=="__main__":
    main()
