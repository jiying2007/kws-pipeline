"""Stress the independent streaming branches on speaker-held-out negative clips."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_incremental43 import ROOT, LIB, Window, runners, collect
from tools.codex_assets.iford_fusion43 import scores, merge
from tools.codex_assets.iford_stream35 import human


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--shard", type=int, choices=range(3), required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--temporal",type=Path,help="Gate45 temporal heads and QDQ primary")
    p.add_argument("--extra-heads",type=Path,nargs="+",help="report independent score maxima per held-out speaker")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--adjacent",action="store_true")
    p.add_argument("--soft-path", action="store_true")
    a = p.parse_args()
    extra = {path.stem:json.loads(path.read_text()) for path in (a.extra_heads or [])}
    if extra:
        from tools.codex_assets import iford_temporal45 as temporal
        if len(extra)!=len(a.extra_heads) or any(m["teacher"]!=temporal.PIN for m in extra.values()):
            p.error("duplicate name or wrong teacher")
    torch.set_num_threads(1)
    window = Window(a.package, LIB)
    run, _ = runners(window, False)
    model = json.loads((ROOT/"build/iford-gate43/classifier.json").read_text())["model"]
    if a.temporal:
        from tools.codex_assets.iford_replay45 import old, GRAPH, temporal
        net = old.npu_ptq.session(GRAPH.read_bytes())
        first, second = [json.loads((a.temporal/n).read_text())
                         for n in ("control.json","continuous/seed2.json")]
    report = []
    for group, raw, spans in human():
        if int(group)%3 != a.shard:
            continue
        item = dict(group=group, pcm=spans[0][-1], samples=len(raw)//2)
        if not a.dry_run:
            frames = collect(window, run, raw+bytes(-len(raw)%1280+18*1280))
            t, q, h = map(np.asarray, zip(*frames))
            path, cls = scores(q, h, model)
            joint = np.sqrt(path*cls)
            if a.soft_path:
                from tools.codex_assets.iford_replay48 import soft_path
                soft = soft_path(q)
                item["soft_max"] = soft.max(0).tolist()
                item["soft_events"] = len(merge([], t, soft, .65))
            if a.adjacent:
                from tools.codex_assets.iford_eval47 import adjacent
                cross = adjacent(path,cls)
                item["adjacent_max"] = cross.max(0).tolist()
                item["adjacent_events"] = len(merge([],t,cross,.70))
            item["joint"] = len(merge([], t, joint, (.60,.70)))
            item["path_max"] = path.max(0).tolist()
            item["path"] = {str(v):len(merge([], t, path, v)) for v in (.3,.5,.55,.65,.7,.75)}
            if extra:
                item["maxima"] = {key:temporal.predict(net46,q,h).max(0).tolist()
                                  for key,net46 in extra.items()}
            if a.temporal:
                w = old.primary(net,raw+bytes(-len(raw)%1280+18*1280))[0]
                pair = np.minimum(w[:-1,1:],w[1:,1:])
                peak = np.stack([pair[max(0,2*b-31):2*b+1].max(0) for b in t])
                for label,values in (("a",np.sqrt(peak*temporal.predict(first,q,h))),
                                     ("b",temporal.predict(second,q,h))):
                    item[label] = values.max(0).tolist()
                    item[label+"_events"] = len(merge([],t,values,.7 if label=="a" else .999))
        report.append(item)
        print(group, item.get("joint"), item.get("path_max"), flush=True)
    if len(report)!=5:
        raise ValueError("missing groups")
    if not a.dry_run:
        if not a.output:
            p.error("need --output")
        with a.output.open("x") as f:
            json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
