"""Compare two timestamped wake callback streams without raw logs or audio."""
import argparse
import json
from pathlib import Path


def align(left, right, tolerance=1000):
    """Maximise one-to-one matches, then minimise clock distance, for one word."""
    a, b = sorted(left), sorted(right)
    prev = [(0, 0)] * (len(b)+1)
    for x in a:
        current = [(0, 0)]
        for j, y in enumerate(b,1):
            best = max(prev[j],current[-1])
            if abs(x-y)<=tolerance:
                n, cost = prev[j-1]
                best = max(best,(n+1,cost-abs(x-y)))
            current.append(best)
        prev = current
    return prev[-1][0]


def validate(data, tolerance):
    if type(tolerance) is not int or tolerance<0 or set(data)!={"qivw","kws"}:
        raise ValueError("expected qivw/kws event arrays and nonnegative tolerance")
    for stream in data.values():
        if not isinstance(stream,list) or any(type(ms) is not int or ms<0 or
                type(slot) is not int or slot not in (0,1) for ms,slot in stream):
            raise ValueError("expected [milliseconds from common origin, slot] pairs")


def compare(data, tolerance):
    validate(data, tolerance)
    report = {}
    for slot, word in enumerate(("小窝小窝","你好小窝")):
        a,b = ([t for t,s in data[k] if s==slot] for k in ("qivw","kws"))
        count = align(a,b,tolerance)
        report[word] = dict(qivw=len(a),kws=len(b),paired=count,
                            qivw_only=len(a)-count,kws_only=len(b)-count)
    return report


def labeled(data, trials):
    """Score only explicitly annotated, nonoverlapping intervals [start,end)."""
    validate(data,0)
    if not isinstance(trials,list) or not trials:
        raise ValueError("need annotated trials")
    last=0
    for row in trials:
        if not isinstance(row,list) or len(row)!=3 or any(type(v) is not int for v in row):
            raise ValueError("expected [start_ms,end_ms,slot] rows")
        start,end,slot=row
        if not last<=start<end or slot not in (-1,0,1):
            raise ValueError("bad interval, overlap or slot")
        last=end
    report={}
    paired=[dict(both=0,kws_only=0,qivw_only=0,neither=0) for _ in range(2)]
    outcomes=[{} for _ in trials]
    for engine,events in data.items():
        events=sorted(events)
        cursor=0
        words=[dict(attempts=0,hits=0,wrong=0,duplicates=0) for _ in range(2)]
        noise=false=outside=0
        for ix,(start,end,slot) in enumerate(trials):
            while cursor<len(events) and events[cursor][0]<start:
                outside+=1
                cursor+=1
            begin=cursor
            while cursor<len(events) and events[cursor][0]<end:
                cursor+=1
            if slot==-1:
                noise+=end-start
                false+=cursor-begin
                continue
            matches=sum(k==slot for _,k in events[begin:cursor])
            outcomes[ix][engine]=matches>0
            item=words[slot]
            item["attempts"]+=1
            item["hits"]+=int(matches>0)
            item["duplicates"]+=max(0,matches-1)
            item["wrong"]+=cursor-begin-matches
        for item in words:
            n=item["attempts"]
            item["miss_rate"]=(n-item["hits"])/n if n else None
        report[engine]=dict(by_slot=words,negative_ms=noise,false_events=false,
                            false_per_hour=false*3600000/noise if noise else None,
                            unscored_events=outside+len(events)-cursor)
    for (_,_,slot),row in zip(trials,outcomes):
        if slot>=0:
            key=("both" if row["kws"] else "qivw_only") if row["qivw"] else (
                "kws_only" if row["kws"] else "neither")
            paired[slot][key]+=1
    report["paired_by_slot"]=paired
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events",type=Path,help="JSON with qivw/kws arrays of [relative_ms,slot]")
    p.add_argument("--tolerance-ms",type=int,default=1000)
    p.add_argument("--dry-run",action="store_true",help="validate input only")
    p.add_argument("--trials",type=Path,help="independent JSON [start_ms,end_ms,slot] rows, -1 for negative")
    args = p.parse_args()
    data=json.loads(args.events.read_text())
    result = (labeled(data,json.loads(args.trials.read_text())) if args.trials
              else compare(data,args.tolerance_ms))
    print("valid" if args.dry_run else json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
