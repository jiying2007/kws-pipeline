"""Two-lane completion emission and one-to-one offline evaluation.
No carrier boundaries are read by the emission policy. Times are samples.
"""
import math
from collections import Counter

def emit_events(windows,threshold,competition=True,cooldown=0,global_cooldown=False):
    if threshold<0 or cooldown<0:raise ValueError("invalid policy")
    last=[-10**18]*2;finish=0;emits=[];suppressed=[];all_cross=[]
    for w in windows:
        cut=w['cut'];lat=w['latency_ms'];score=w['score']
        if not math.isfinite(lat) or lat<0 or len(score)!=2 or any(not math.isfinite(x)or x<0 or x>1 for x in score):raise ValueError('invalid window')
        finish=max(cut,finish)+math.ceil(lat*16)
        candidates=[i for i,v in enumerate(score)if v>=threshold]
        for lane in candidates:
            e=dict(lane=lane,available=finish,cut=cut,lo=w['lo'],score=score[lane])
            all_cross.append(e)
            if competition and not score[lane]>score[1-lane]:
                suppressed.append(dict(e,reason='competition'));continue
            prev=max(last)if global_cooldown else last[lane]
            if finish-prev<cooldown:
                suppressed.append(dict(e,reason='cooldown'));continue
            emits.append(e);last[lane]=finish
    return dict(emissions=emits,suppressed=suppressed,crossings=all_cross)

def associate(events,emissions,deadline_samples=8000):
    # Offline one-to-one association; ambiguity reported, not assumed resolved.
    used=set();counts=Counter();delays=[];matched=[]
    for x in emissions:
        span=[(i,e)for i,e in enumerate(events)if e['lane']==x['lane'] and x['lo']<e['end'] and x['cut']>e['start']]
        good=[(i,e)for i,e in span if e['start']<x['available']<=e['end']+deadline_samples]
        if len(good)>1:counts['ambiguous']+=1
        avail=[(i,e)for i,e in good if i not in used]
        if avail:
            i,e=min(avail,key=lambda t:(abs(x['available']-t[1]['end']),t[0]));used.add(i);counts['matched']+=1;delays.append(x['available']-e['end']);matched.append(i)
        elif good:counts['duplicate']+=1
        elif any(x['available']>e['end']+deadline_samples for i,e in span):counts['late']+=1
        else:counts['false']+=1
    counts['events']=len(events);counts['miss']=len(events)-len(used);counts['emissions']=len(emissions)
    return dict(counts=dict(counts),matched_events=matched,delays_samples=delays)
