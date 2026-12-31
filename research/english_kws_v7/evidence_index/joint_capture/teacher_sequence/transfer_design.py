"""Frozen trained-word 2x2 voice/carrier transfer pilot; not unseen-word CHECK."""
from pathlib import Path
import json
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p))
T=J(R/'v1320_grounded/design.json');rows=[];fam=[]
for j in (0,2,4):
 f=T['families'][j];fam.append(f)
 for root,voices in [('kitten',('edith','eleanor')),('piper',('608','610'))]:
  for vi,voice in enumerate(voices):
   for ci in (0,1):
    for role in (0,1):
     r=next(r for r in T['rows']if r['family']==j and r['root']==root and r['carrier']==0 and r['role']==role and r['source']==root+'-'+voices[0])
     words=list(r['words']);parts=[list(x)for x in r['parts']]
     if ci:words[0]='now';parts[0]=['N','AW1']
     foil=list(words);foil[r['body_index']]=r['foil_body']
     rows.append(dict(r,i=len(rows),family=j,words=words,parts=parts,phones=sum(parts,[]),expected=' '.join(words),foil=' '.join(foil),source=root+'-'+voice,carrier=ci,voice_new=bool(vi),carrier_new=bool(ci),selected_for_mask=False,train_reference_id=r['i']))
assert len(rows)==48
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,scope='Same trained lexical paths, source roots fixed, unobserved voice and carrier crossed. Old carrier/voice is deterministic re-render control (new independent noise). New carrier swaps please to now; no new words or training.'),indent=2)+'\n')
