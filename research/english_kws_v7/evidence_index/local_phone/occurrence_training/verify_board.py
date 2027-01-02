"""Held template independence and exposure receipts by actual admitted root."""
import json,collections,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;V=P.parent/'v1375_context'
J=lambda x:json.loads(x.read_text())
def template(t):return (t['pre'],t['post'])
def flank(t):return (t['pre_phones'][-1][-1].rstrip('012')if t['pre_phones']else None,t['post_phones'][0][0].rstrip('012')if t['post_phones']else None)
def main():
 old=J(V/'selection.json');d=J(P/'selection.json');receipt=J(V/'admission-aggregate.json')['train_matched']
 train={template(t)for f in old['families']if f['split']=='TRAIN'for t in f['contexts']};trainflanks={flank(t)for f in old['families']if f['split']=='TRAIN'for t in f['contexts']}
 held={s:{template(t)for f in d['families']if f['split']==s for t in f['contexts']}for s in ('CAL','LOCKED')}
 assert not (train&held['CAL'] or train&held['LOCKED'] or held['CAL']&held['LOCKED'])
 actual={}
 for rt,indices in receipt.items():
  c=collections.Counter();exposed={flank(t)for i,f in enumerate(old['families'])if i in indices for t in f['contexts']}
  for f in d['families']:
   for t in f['contexts']:
    assert (flank(t)in trainflanks)==(t['panel']=='familiar')
    c['|'.join((f['split'],t['panel'],f['phrase_pos'],'seen'if flank(t)in exposed else'unseen'))]+=1
  actual[rt]=dict(c)
 out=dict(scope='nominal planned familiar; actual V1375 admitted TRAIN flank exposure by root; older historical pretraining may know flanks, not held-root',held_template_count={k:len(v)for k,v in held.items()},train_template_count=len(train),actual=actual)
 (P/'board-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
