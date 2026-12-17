"""Adapt existing four heads to real S02 traces, with frozen 49B controls."""
import argparse
import json
from pathlib import Path
from tools.codex_assets.iford_capture52 import IMAGE, BUILD, inc, torch
from tools.codex_assets.iford_replay50 import REF, replay, read, dominates
from tools.codex_assets.iford_mine50 import refine

HEADS = [BUILD/"iford-gate45/control.json",BUILD/"iford-gate45/continuous/seed2.json",
         BUILD/"iford-gate46/large-45.json",REF/"expanded-45.json"]
SUITES = ("mixed","speech","transfer","repeat","clean","overlap","background")


def training(root):
    meta = read(BUILD/"iford-teacher32/targets/teachers.json")
    labels = {r["pcm"]:r["label"] for r in meta["alignment"]}
    rows = {}
    for shard in range(4):
        part = torch.load(root/f"part{shard}.pt",weights_only=True,map_location="cpu")
        if part["image"]!=IMAGE:
            raise ValueError("training encoder mismatch")
        for i,key,mode,x,y in part["rows"]:
            if (i%4!=shard or key!=meta["pcm"][i] or (i,mode) in rows or
                    x.shape!=(len(y),6,136) or not torch.isfinite(x).all() or
                    int(y.max())!=labels.get(key,0) or not torch.all((y<=0)|(y==labels.get(key,0)))):
                raise ValueError("unverified training view")
            rows[i,mode] = x,y
    expected = {(i,m) for i,key in enumerate(meta["pcm"])
                for m in ([0,1+i%3] if labels.get(key,0) else [i%4])}
    if set(rows)!=expected:
        raise ValueError("incomplete training views")
    x,y = [torch.cat(part) for part in zip(*rows.values())]
    print("training",len(rows),len(y),torch.bincount(y+1).tolist(),flush=True)
    return x,y


def evaluate(root,models,legacy=False,weights_only=False):
    frozen = read(REF/"comparison.json")
    out = {}
    if weights_only:
        folder = root/"weights"
        digest = inc.sha256((folder/"stream.img").read_bytes()).hexdigest()
        if digest!=read(folder/"comparison.json")["image"]:
            raise ValueError("wrong control image")
    paths = [REF/f"{name}-0.npz" for name in SUITES]
    if legacy:
        paths = sorted(REF.glob("*.npz")) + [REF/"hold/transfer-3.npz"]
        paths += [BUILD/f"iford-gate50/{name}-1.npz" for name in SUITES]
        if len(paths)!=36:
            raise ValueError("incomplete phase set")
    for source in paths:
        name = source.stem if legacy else source.stem.split("-")[0]
        base,correct = replay(source,{},frozen.get(source.stem),return_hits=True)
        item = {"49B":base+[0,0]}
        alt = None if legacy else (BUILD/f"iford-gate51/s02-{name}.npz",IMAGE)
        if weights_only:
            alt = (folder/f"s02-{name}.npz",digest)
        for key,heads in models.items():
            metrics,hits = replay(source,{},None,return_hits=True,replacement=alt,head_overrides=heads)
            item[key] = metrics+[len(correct-hits),len(hits-correct)]
        if not legacy:
            reference = folder if weights_only else BUILD/"iford-gate51"
            if item["weights" if weights_only else "51"][:6]!=read(reference/"comparison.json")["suites"][name]["new"]:
                raise ValueError("unadapted replay drift")
        out[name] = item
        print(name,flush=True)
    for key in models:
        delta = [sum(row[key][i]-row["49B"][i] for row in out.values()) for i in (0,1,2,3,6,7)]
        print(key,delta,all(dominates(row[key][:7],row["49B"][:7]) for row in out.values()))
    dest = "weights/evaluation.json" if weights_only else ("legacy.json" if legacy else "evaluation.json")
    with (root/dest).open("x") as f:
        json.dump(out,f,allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--reuse",action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--legacy",action="store_true")
    group.add_argument("--weights-only",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if inc.sha256((BUILD/"iford-gate51/stream.img").read_bytes()).hexdigest()!=IMAGE:
        raise ValueError("wrong image")
    data = training(a.root)
    if a.dry_run:
        return
    inputs = [inc.sha256((a.root/f"part{i}.pt").read_bytes()).hexdigest() for i in range(4)]
    models = {} if a.legacy else {"weights" if a.weights_only else "51":{}}
    for seed in (45,2346,3407):
        heads = {}
        for j,path in enumerate(HEADS):
            parent = inc.sha256(path.read_bytes()).hexdigest()
            dest = a.root/f"head{j}-{seed}.json"
            if not a.reuse:
                weights = refine(read(path),data,seed,.5)
                with dest.open("x") as f:
                    json.dump(dict(parent=parent,teacher=read(path)["teacher"],inputs=inputs,
                                   image=IMAGE,seed=seed,weights=weights),
                              f,allow_nan=False)
            model = read(dest)
            if (model["parent"],model["inputs"],model["image"],model["seed"])!=(parent,inputs,IMAGE,seed):
                raise ValueError("adaptation identity mismatch")
            heads[path] = model
        models[f"all-{seed}"] = heads
        models[f"fourth-{seed}"] = {HEADS[-1]:heads[HEADS[-1]]}
        for j in range(3):
            models[f"single{j}-{seed}"] = {HEADS[j]:heads[HEADS[j]]}
        print("trained",seed,flush=True)
    evaluate(a.root,models,a.legacy,a.weights_only)


if __name__=="__main__":
    main()
