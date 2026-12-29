"""Two-lane completion emission and one-to-one offline evaluation.
No carrier boundaries are read by the emission policy. Times are samples.
"""
import math
from collections import Counter, deque

def emit_events(windows,threshold,competition=True,cooldown=0,global_cooldown=False):
    if not math.isfinite(threshold) or threshold < 0 or not math.isfinite(cooldown) or cooldown < 0:
        raise ValueError("invalid policy")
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

def _associate_maximum(candidates):
    """Prefer local end proximity while allowing reassignment to maximize matches."""
    assigned_to_event = {}
    assigned_to_emission = {}
    for start in range(len(candidates)):
        pending = deque([start])
        predecessor = {}
        while pending:
            emission = pending.popleft()
            for event in candidates[emission]:
                if event in predecessor:
                    continue
                predecessor[event] = emission
                owner = assigned_to_event.get(event)
                if owner is not None:
                    pending.append(owner)
                    continue
                # Flip the alternating path to keep earlier emissions matched.
                while event is not None:
                    emission = predecessor[event]
                    previous_event = assigned_to_emission.get(emission)
                    assigned_to_event[event] = emission
                    assigned_to_emission[emission] = event
                    event = previous_event
                pending.clear()
                break
    return assigned_to_emission


def associate(events, emissions, deadline_samples=8000):
    # Offline assignment; ambiguity is reported independently of the assignment.
    if not math.isfinite(deadline_samples) or deadline_samples < 0:
        raise ValueError("invalid association deadline")
    candidates = []
    late = []
    counts = Counter()
    for emission in emissions:
        available = emission["available"]
        span = [
            i for i, event in enumerate(events)
            if event["lane"] == emission["lane"]
            and emission["lo"] < event["end"]
            and emission["cut"] > event["start"]
        ]
        good = [
            i for i in span
            if events[i]["start"] < available <= events[i]["end"] + deadline_samples
        ]
        good.sort(key=lambda i: (abs(available - events[i]["end"]), i))
        candidates.append(good)
        late.append(any(available > events[i]["end"] + deadline_samples for i in span))
        if len(good) > 1:
            counts["ambiguous"] += 1

    assignment = _associate_maximum(candidates)
    matches = []
    delays = []
    for index, emission in enumerate(emissions):
        if index in assignment:
            event = assignment[index]
            counts["matched"] += 1
            matches.append(event)
            delays.append(emission["available"] - events[event]["end"])
        elif candidates[index]:
            counts["duplicate"] += 1
        elif late[index]:
            counts["late"] += 1
        else:
            counts["false"] += 1
    counts["events"] = len(events)
    counts["miss"] = len(events) - len(assignment)
    counts["emissions"] = len(emissions)
    return dict(counts=dict(counts), matched_events=matches, delays_samples=delays)
