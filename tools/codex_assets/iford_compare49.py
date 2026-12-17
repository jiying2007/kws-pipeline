"""Compare causal rescues across independently inferred chunk origins."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.codex_assets.iford_capture49 import BUILD, inc, r, read, soft_path
from tools.codex_assets.iford_select46 import dominates


def conditional(t, values, requests, busy, scores, floor, support, additional):
    """Reuse the last or next scan within six blocks; no retroactive events."""
    events = {}
    extra = set()
    pending = set(requests)
    for i in np.flatnonzero(values.max(1) >= floor):
        at, k = int(t[i]), int(values[i].argmax())
        recent = [j for j in range(at-6, at+1) if j in pending]
        upcoming = [j for j in range(at+1, at+7) if j in pending]
        if recent:
            end = recent[-1]
        elif upcoming:
            end = upcoming[0]
        elif (additional and at+6 in scores and
              not any(j in busy for j in range(at, at+7))):
            end = at+6
            pending.add(end)
            extra.add(end)
        else:
            continue
        hard, learned = scores[end]
        # Production skips the secondary classifier on most hard matches.
        if max(hard) or learned[k] <= learned[1-k]:
            continue
        if learned[k] >= support:
            events.setdefault(max(at, end), k+1)
    return events, len(extra)


def replay(root, name, shift, heads):
    with np.load(root/f"{name}-{shift}.npz") as d:
        w, t, q, h = (d[key] for key in ("w", "t", "q", "h"))
        info = json.loads(str(d["info"]))
    with np.load(BUILD/f"iford-gate45/{name}.npz") as d:
        spans = json.loads(str(d["spans"]))
        if (str(d["pcm"]) != info["original"] or info["engine"] != inc.L5_DIGEST
                or [[a+shift,b+shift,k,s] for a,b,k,s in spans] != info["spans"]):
            raise ValueError("mixed suite or misaligned labels")
    seq, word = r.old.scores(q, h, heads["original"])
    paths = list(r.old.aligned(w, t, seq))
    win = r.old.support(w, info["requests"], info["scores"])
    rescue = {b:k for b,k,x,y,z in r.old.corroborated(paths,win) if x>=.45 and y>=.30 and z>=.50}
    rescue.update({b:k for b,k,x,y in paths if x>=.25 and y>=.55})
    pair = np.minimum(w[:-1,1:], w[1:,1:])
    peaks = np.stack([pair[max(0,2*b-31):2*b+1].max(0) for b in t])
    stream = r.proposals(t, np.sqrt(seq*word), (.60,.70))
    pred = {key:r.temporal.predict(head,q,h) for key,head in heads.items() if key != "original"}
    extra = {**r.proposals(t,pred["large"],.999), **r.proposals(t,np.sqrt(peaks*pred["control"]),.7),
             **r.proposals(t,pred["prior"],.999), **r.proposals(t,seq,.7), **rescue}
    base = dict(info["events"])
    report, cache = {}, {}
    baseline_events = r.old.combine(base, stream, extra)

    def trials(events):
        # Preserve individual correct trials even when aggregate hits tie.
        by_trial = r.old.bench.r.split(dict(events=[k for _,k in events],
            hit_blocks=[i for i,_ in events],confirm_blocks=[]),info["spans"])
        return {i for i,row in enumerate(by_trial) if row["label"]>0 and
                row["events"] == [row["label"]]}

    prior_hits = trials(baseline_events)

    def score(label, adds, count=0):
        events = r.old.combine(base, stream, {**adds, **extra})
        key = tuple(map(tuple,events))
        if key not in cache:
            cache[key] = r.metrics(events,info["spans"],info["names"]) + [len(prior_hits-trials(events))]
        report[label] = cache[key] + [count]

    score("baseline", {})
    soft = soft_path(q)
    score("gate48", r.proposals(t, soft, .65))
    if shift == 0:
        ref = read(BUILD/"iford-gate48/replay.json")
        for label, prior in (("baseline","baseline"), ("gate48","independent/sum/0.65")):
            if report[label][:6] != ref[prior][name]:
                raise ValueError(("zero shift drift", name, label, report[label], ref[prior][name]))
    scores = {int(k):v for k,v in info["scores"].items()}
    reuse = {}
    for floor in (.40,.50,.55,.60,.65):
        for support in (.20,.35,.50,.60,.70):
            for add in (False, True):
                matches, cost = conditional(t, soft, info["requests"], set(info["busy"]),
                                             scores, floor, support, add)
                score(f"verify/{int(add)}/{floor}/{support}", matches, cost)
                if not add and support == .50:
                    reuse[floor] = matches
    for kind in ("aligned","expanded"):
        pred[kind] = np.mean([pred[f"{kind}-{seed}"] for seed in (45,2346,3407)],axis=0)
    for label, values in pred.items():
        if label in ("control","prior","large"):
            continue
        for branch, p in (("word",values), ("path",np.sqrt(soft*values)), ("pair",np.sqrt(peaks*values))):
            for limit in (.4,.5,.6,.65,.7,.75,.8,.85,.9,.95,.98,.99,.995,.999):
                score(f"{branch}/{label}/{limit}", r.proposals(t,p,limit))
    for seed in (45, 2346, 3407):
        head = pred[f"expanded-{seed}"]
        for threshold in (.95, .98, .99, .995, .999):
            for floor, confirmed in reuse.items():
                proposals = r.proposals(t, head, threshold)
                score(f"joint/{seed}/{threshold}/{floor}", {**proposals, **confirmed})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true",help="inspect available phases without selecting")
    p.add_argument("--output",type=Path)
    a = p.parse_args()
    r.torch.set_num_threads(1)
    root = BUILD/"iford-gate45"
    heads = dict(original=read(r.BASE/"classifier.json")["model"], control=read(root/"control.json"),
                 prior=read(root/"continuous/seed2.json"), large=read(BUILD/"iford-gate46/large-45.json"))
    for mode in ("aligned","expanded"):
        for seed in (45,2346,3407):
            key = f"{mode}-{seed}"
            heads[key] = read(a.root/f"{key}.json")
    rows = {}
    for name in ("clean","overlap","background","repeat","speech","transfer","mixed"):
        for shift in (0,2,4,6):
            if a.dry_run and not (a.root/f"{name}-{shift}.npz").exists():
                continue
            result = replay(a.root, name, shift, heads)
            rows[f"{name}-{shift}"] = result
            print(name,shift,result["baseline"][:4],result["gate48"][:4],flush=True)
    if a.dry_run:
        return
    if not a.output or len(rows) != 28:
        p.error("need output and all phases")
    improvements = []
    for key in result:
        if all(dominates(v[key][:7],v["baseline"][:7]) for v in rows.values()):
            gains = [sum(v[key][i]-v["baseline"][i] for v in rows.values()) for i in (0,1)]
            if sum(gains):
                improvements.append((gains,key))
    print("variants",len(result)-1,"improved",len(improvements),sorted(improvements, reverse=True)[:12])
    with a.output.open("x") as f:
        json.dump(rows,f,allow_nan=False)


if __name__ == "__main__":
    main()
