"""Predeclare equal-presentation multi-view schedules on qualified development groups."""
import itertools
import numpy as np
def make_schedule(groups,views,qualified,legacy,steps=96,seed=1091):
    if len(groups)<2 or len(set(groups))!=len(groups)or len(views)<3 or len(set(views))!=len(views)or len(legacy)!=2 or any(x not in views for x in legacy) or steps<1:raise ValueError('invalid schedule')
    for g in groups:
        if any(g not in qualified[x]for x in legacy)or not any(g in qualified[x]for x in views if x not in legacy):raise ValueError('group lacks qualified matched views')
    rng=np.random.default_rng(seed);schedule=np.stack([rng.choice(len(groups),2,replace=False)for _ in range(steps)]);pairs=[]
    for ix in schedule:
        pp=[]
        for j in ix:
            g=groups[j];opts=[p for p in itertools.combinations([src for src in views if g in qualified[src]],2)if set(p)!=set(legacy)]
            p=opts[int(rng.integers(len(opts)))];pp.append(tuple(p if rng.integers(2)==0 else p[::-1]))
        pairs.append(pp)
    return schedule,pairs
