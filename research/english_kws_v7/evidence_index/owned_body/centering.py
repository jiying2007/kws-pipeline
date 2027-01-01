"""Audit held 2x2 scores without refitting or changing thresholds."""
import collections,json,sys
from pathlib import Path
import numpy as np
def decompose(matrix):
    x=matrix[0][0]-matrix[0][1]
    y=matrix[1][0]-matrix[1][1]
    d=x-y;b=(x+y)/2
    # Compare to direct signed classification, including exact tie.
    if (x>0>y)!=(d>0 and abs(b)<d/2):raise ValueError('decomposition')
    return d,b
def summarize(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['arm'],r['group'])].append(decompose(r['logits']))
    out={}
    for (arm,group),v in groups.items():
        d,b=np.array(v).T
        out.setdefault(arm,{})[group]=dict(n=len(d),direction=int((d>0).sum()),centered=int(((d>0)&(abs(b)<d/2)).sum()),median_d=float(np.median(d)),median_abs_b=float(np.median(abs(b))))
    return out
if __name__=='__main__':
    P=Path(__file__).resolve().parent;R=P.parent/'v1347_reciprocal'
    out={s:summarize(json.loads((R/(s+'-paired-receipt.json')).read_text()))for s in ('cal','locked')}
    (P/'centering-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
    for split,arms in out.items():
        for arm,gs in arms.items(): print(split,arm,{k:sum(g[k]for g in gs.values())for k in ('n','direction','centered')},flush=True)
