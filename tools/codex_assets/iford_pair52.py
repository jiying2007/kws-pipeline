"""Verify both changes together across all phases and verify the primary-supported branch."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_adapt52 import BUILD, REF, HEADS, replay, read, dominates, torch
from tools.codex_assets.iford_export52 import validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    third = validate(a.root)
    dest = a.root/"pair"
    first = read(dest/"control.json")
    if first!=read(a.root/"verified/head0-45.json") or first["weights"]!=read(a.root/"head0-45.json")["weights"]:
        raise ValueError("wrong first head")
    paths = sorted(REF.glob("*.npz")) + [REF/"hold/transfer-3.npz"]
    paths += sorted((BUILD/"iford-gate50").glob("*-1.npz"))
    paths += sorted((a.root/"hold").glob("*.npz"))
    if len(paths)!=42 or len(set(f.name for f in paths))!=42:
        raise ValueError("incomplete phase set")
    result = {}
    for f in paths:
        base,correct = replay(f,{},None,return_hits=True)
        trial = dict(base=base)
        for name,heads in (("first",{HEADS[0]:first}),("both",{HEADS[0]:first,HEADS[2]:third})):
            row,hits = replay(f,{},None,return_hits=True,head_overrides=heads)
            trial[name] = row+[len(correct-hits),len(hits-correct)]
            if row!=base or hits!=correct:
                print(name,f.stem,base,trial[name],flush=True)
        result[f.stem] = trial
    if a.dry_run:
        return
    groups = [row for i in range(3) for row in read(dest/f"negative{i}.json")]
    expected = {v["group"]:v["pcm"] for i in range(3) for v in read(REF/f"negative{i}.json")}
    if len(groups)!=15 or {v["group"]:v["pcm"] for v in groups}!=expected:
        raise ValueError("incomplete held-out negatives")
    triggers = sum(v["a_events"] for v in groups)
    print("held-out",triggers,max(max(v["a"]) for v in groups))
    with (dest/"result.json").open("x") as f:
        json.dump(dict(rows=result,triggers=triggers),f,allow_nan=False)
    if triggers or not all(dominates(x["both"][:6],x["base"]) and not x["both"][6]
                           for x in result.values()):
        raise ValueError("regression")
    lines = []
    for i,net in enumerate((first,read(HEADS[1]))):
        if len(net["weights"])!=8:
            raise ValueError("invalid weights")
        for j,arr in enumerate(net["weights"]):
            v = np.asarray(arr)
            if v.shape!=np.shape(read(HEADS[i])["weights"][j]) or not np.isfinite(v).all():
                raise ValueError("invalid parameters")
            lines.append(f"static const float t45_{i}_{j}[]={{"+",".join(float(x).hex()+"f" for x in v.flatten())+"};")
    with (dest/"weights45.h").open("x") as f:
        f.write("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
