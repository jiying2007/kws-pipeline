"""Synthetic board provenance and nominal phone-path collision cross-check."""
import json,collections,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
norm=lambda q:tuple(x.rstrip('012')for x in q)
def main():
 s=J(P/'selection.json');groups={};flanks={}
 for rt in ('piper','kitten','flite'):
  d=J(P/rt/'check-manifest.json');f=P/rt/'check-audio.npz';assert sha(f)==d['audio_sha'];z=np.load(f)
  for r in d['rows']:
   y=z[r['pcm_key']];assert hashlib.sha256(y.tobytes()).hexdigest()==r['pcm_sha'];k=(r['split'],r['panel'],r['phrase_pos'],r['source'],r['condition']);groups.setdefault(rt+'|'+'|'.join(k),0);groups[rt+'|'+'|'.join(k)]+=1
  for split in ('TRAIN','CAL','LOCKED'):
   a=[r for r in d['rows']if r['split']==split and r['condition']=='clean'];assert len({r['source']for r in a})==(2 if split=='TRAIN'else 1)
 for s0,v in s['templates'].items():
  for panel,ts in v.items():
   flanks[s0+'|'+panel]=[(norm(t['pre_phones'][-1])[-1]if t['pre_phones']else None,norm(t['post_phones'][0])[0]if t['post_phones']else None)for t in ts]
 for pos in ('initial','medial','final'):
  train=set(map(tuple,flanks[pos+'|repeat']+flanks[pos+'|diverse']));assert all(tuple(x)in train for x in flanks[pos+'|familiar']);assert not set(map(tuple,flanks[pos+'|novel']))&train
 q=dict(scope='statistical selection, not pronunciation truth; familiar/new flank measured on nominal CMU paths; CAL/LOCKED share templates but not lexical families/voices',groups=groups,flanks=flanks)
 (P/'board-aggregate.json').write_text(json.dumps(q,indent=2)+'\n')
 print(len(groups),sum(groups.values()),flanks,flush=True)
if __name__=='__main__':main()
