"""Re-rank only training-speaker negatives using the deployed temporal scorer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_eval55 import run,features,r
from tools.codex_assets.iford_train55 import BUILD
from tools.codex_assets.iford_heads41 import primary_features,predict

INDEX = "8fef47981454a9875dc5cfee222c09b808db6bc965fef5d602e3d4b4877e3232"
HEAD = "c9eb7cdd364b3409cf3efd92fb312cf531ffcd2b57241f7ca0cd1bba895d9ff9"
QDQ = "c7ea269dc6ef524aaec31a883ae1abd42e74c8ba861ff17a938c03f0127d1b35"


def pinned(file,digest):
    raw = file.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("source drift "+str(file))
    return raw


def heads():
    return json.loads(pinned(BUILD/"iford-heads41/heads.json",HEAD))


def examples():
    pool = BUILD/"iford-cascade35/pool"
    meta = json.loads(pinned(pool/"index.json",INDEX))
    audio = pool/"speech.pt"
    digest = sha256()
    with audio.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            digest.update(block)
    if digest.hexdigest()!=meta["digest"]:
        raise ValueError("training cache drift")
    split = json.loads(pinned(BUILD/"himia-hardneg-20260928/speaker-split.json",
                       "d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1"))
    ids = sorted({s for s,_,_ in meta["rows"]})
    if set(ids)!=set(split["train_speakers"]) or set(ids).intersection(split["holdout_speakers"]):
        raise ValueError("speaker overlap")
    waves = torch.load(audio,weights_only=True,mmap=True,map_location="cpu")
    if len(waves)!=9337 or len(meta["rows"])!=len(waves):
        raise ValueError("incomplete training pool")
    for i,(speaker,_,_) in enumerate(meta["rows"]):
        yield ids.index(speaker),waves[i]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    net = r.old.npu_ptq.session(pinned(BUILD/"iford-gate55/dual/word31.qdq.onnx",QDQ))
    head = heads()["primary"]
    rows = list(examples())
    if args.dry_run:
        return
    selected = []
    for j in range(0,len(rows),48):
        batch = rows[j:j+48]
        # Silence separates source recordings. Score within the declared training set only.
        blocks = [torch.nn.functional.pad(x,(0,(-len(x))%640+16*640)) for _,x in batch]
        x = features(torch.nn.functional.pad(torch.cat(blocks),(80,0))).numpy()
        z = run(net,x)
        v = primary_features(z[:,:9])[2]
        score = predict(head,v)
        t = 0
        for (speaker,_),block in zip(batch,blocks):
            end = t+len(block)//320
            peak = score[t:end-1].argmax(0)+t
            selected.append((speaker,v[peak],score[peak,[0,1]]))
            t = end
        if t!=len(z):
            raise ValueError("frame misalignment")
        if j%960==0:
            print("processed",len(selected),flush=True)
    ids,x,y = map(np.asarray,zip(*selected))
    print(len(x),"above 0.35", (y>=.35).sum(0))
    with (args.root/"mined.npz").open("xb") as f:
        np.savez(f,ids=ids,x=x.astype(np.float32),y=y,head=HEAD,graph=QDQ,source=INDEX)


if __name__=="__main__":
    main()
