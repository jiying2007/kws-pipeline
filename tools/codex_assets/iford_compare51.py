"""Compare S02 stream candidates in the unchanged 49B cascade and on frame drift."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_replay50 import REF, r, read, replay, dominates


def compare(root, digest, name, frozen):
    source = REF/f"{name}-0.npz"
    path = root/f"s02-{name}.npz"
    base, good = replay(source,{},frozen[source.stem],return_hits=True)
    new, hits = replay(source,{},None,replacement=(path,digest),return_hits=True)
    hybrids = {}
    for part in ("posterior","embedding"):
        metrics, kept = replay(source,{},None,replacement=(path,digest),
                               return_hits=True,replace_part=part)
        hybrids[part] = dict(metrics=metrics,lost=len(good-kept),gained=len(kept-good))
    errors = []
    with np.load(r.BASE/f"fp-{name}.npz") as fp:
        for trace in (source,path):
            with np.load(trace) as sim:
                if not np.array_equal(sim["t"],fp["t"]):
                    raise ValueError("unaligned frame times")
                diff = abs(sim["q"]-fp["q"]).reshape(-1,5)
                errors.append(dict(frames=len(diff),over01=int((diff.max(1)>.1).sum()),
                                   mae=float(diff.mean())))
    return dict(base=base,new=new,lost=len(good-hits),gained=len(hits-good),
                retained=dominates(new,base) and not good-hits,errors=errors,hybrids=hybrids)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    r.torch.set_num_threads(1)
    digest = r.sha256((args.root/"stream.img").read_bytes()).hexdigest()
    frozen = read(REF/"comparison.json")
    results = {}
    for name in ("mixed","repeat","speech","transfer","clean","overlap","background"):
        if args.dry_run and not (args.root/f"s02-{name}.npz").exists():
            continue
        row = compare(args.root,digest,name,frozen)
        results[name] = row
        print(name,row["base"],row["new"],row["lost"],row["gained"])
    print("over01",[sum(v["errors"][i]["over01"] for v in results.values()) for i in range(2)])
    if not args.dry_run:
        with (args.root/"comparison.json").open("x") as f:
            json.dump(dict(image=digest,suites=results),f,allow_nan=False)


if __name__=="__main__":
    main()
