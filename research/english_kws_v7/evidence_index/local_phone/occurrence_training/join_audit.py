"""Inspect nominal and native-mark paths at actual replay joins; no acoustic certainty."""
import sys,json,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'v1373_factorial'))
from train_margin import ids
from admit_context import ref
J=lambda p:json.loads(p.read_text())
def main():
 sel=J(P/'selection.json');out={}
 for rt in ('piper','kitten','flite'):
  rows=J(P/rt/'check-manifest.json')['rows']
  for sp in ('CAL','LOCKED'):
   bank=sorted({ids(q)for f in sel['families']if f['split']==sp and f['intent']for q in f['phones']})
   for panel in ('familiar','novel'):
    a=[r for r in rows if(r['split'],r['condition'],r['panel'])==(sp,'clean',panel)];rng=np.random.default_rng(1376);a=[a[i]for i in rng.permutation(len(a))]
    native=[];edges=[];unknown=0;within_other=0
    for r in a:
     path=tuple(int(z[2])for z in r['marks']);unknown+=int(not r['qualified'] or not path or bool(r['unknown']))
     if native:edges.append(len(native))
     native.extend(path);q=ids(r['qs'][r['role']]);found=[(i,b)for b in bank for i in range(len(path)-len(b)+1)if path[i:i+len(b)]==b]
     within_other+=sum(not(r['intent']and b==q)for i,b in found)
    crossing=sum(any(i<e<i+len(q)for e in edges)for q in bank for i in range(len(native)-len(q)+1)if tuple(native[i:i+len(q)])==q)
    out['|'.join((rt,sp,panel))]=dict(clips=len(a),joins=len(edges),native_mark_join_occurrences=crossing,native_mark_other_within=within_other,clips_unqualified_or_unknown_native=unknown)
 (P/'join-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
