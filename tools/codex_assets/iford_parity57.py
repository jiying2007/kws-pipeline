"""Replay identical unseen frames with PyTorch, ONNX, host QDQ and S02 feedback."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_train57 import cached,data,lower,session
from tools.codex_assets.iford_chain56 import features,primary,read,r
from tools.codex_assets.iford_eval55 import run
from tools.codex_assets.iford_reserve57 import reserve,IMAGES


def measure(z,ref):
    if z.shape!=ref.shape or z.shape[1]!=9 or not torch.isfinite(z).all():
        raise ValueError("invalid acoustic trace")
    result = {}
    for name,cut in (("word",slice(0,3)),("phone",slice(3,9))):
        p,q = [a[:,cut].softmax(1) for a in (z,ref)]
        error = (p-q).abs()
        result[name] = dict(mae=float(error.mean()),peak=float(error.max()),
                            changed=int((p.argmax(1)!=q.argmax(1)).sum()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    raw,spans,names = reserve()
    x = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768)
    result = {}
    for key in ("old","candidate"):
        old = key=="old"
        path = r.GRAPH.parent if old else args.root/"joint1212"
        graph = (path/"word31.onnx").read_bytes()
        quant = (path/"word31.qdq.onnx").read_bytes()
        weight = path.parent/"stream1212/word.pt" if old else path/"word.pt"
        model = data.backbone(torch,"mixed",64).eval()
        model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
        if lower(torch,model)!=graph:
            raise ValueError("wrong weights")
        if not old and sha256(quant).hexdigest()!=read(path/"qdq.json")["model"]:
            raise ValueError("quantization drift")
        step = cached(torch,model)
        state = torch.zeros(1,64,data.HISTORY)
        parts = []
        with torch.no_grad():
            for pair in x.split(2):
                y,state = step(pair.T[None],state)
                parts.append(y[0].T)
        ref = torch.cat(parts)
        with np.load(args.root/f"reserve-{key}.npz") as f:
            meta = json.loads(str(f["info"]))
            image = IMAGES["old"][1] if old else sha256((args.root/"word35.img").read_bytes()).hexdigest()
            if meta["image"]!=image or meta["pcm"]!=sha256(raw).hexdigest():
                raise ValueError("different image or audio")
            offline = torch.from_numpy(f["z"])
        traces = dict(onnx=run(session(graph),x.numpy()),qdq=run(session(quant),x.numpy()),s02=offline)
        torch.testing.assert_close(traces["onnx"],ref,rtol=.0002,atol=.0002)
        result[key] = {}
        for stage,z in traces.items():
            row = measure(z,ref)
            row["events"] = primary(z.numpy(),spans,names)
            result[key][stage] = row
            print(key,stage,len(z),row["events"]["metrics"][:4],row["word"],row["phone"])
    if not args.dry_run:
        with (args.root/"parity.json").open("x") as f:
            json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
