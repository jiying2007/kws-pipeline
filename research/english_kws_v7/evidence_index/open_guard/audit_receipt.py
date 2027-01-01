"""Integrity and score replay from raw lattice receipts, not new model inference."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 F=J(P/'frozen-cal.json');assert F['protocol_sha']==sha(P/'protocol.json')and F['cal_receipt_sha']==sha(P/'CAL-receipt.json')
 results={}
 for split in ('CAL','CHECK'):
  R=J(P/(split+'-receipt.json'));B=J(P/(split+'-board.json'));assert R['board_sha']==sha(P/(split+'-board.json')) and R['protocol_sha']==F['protocol_sha'];audio=P/(split+'-audio.npz');feature=P/(split+'-encoded.npz');assert B['archive_sha']==sha(audio)and R['encoded_sha']==sha(feature)
  x=np.load(audio);z=np.load(feature);assert len(R['rows'])==len(B['rows'])==144
  counts=dict(rows=0,windows=0,score_checks=0,query_checks=0)
  for r,o in zip(R['rows'],B['rows']):
   k=r['key'];assert o['key']==k and o['body_interval']==r['body_interval'] and H(x[k])==r['pcm_sha']==o['pcm_sha'] and H(z[k])==r['encoded_sha']
   qs=set(R['paths']);assert len(qs)==8;length=len(z[k]);assert r['encoded_frames']==length
   expected=[]
   for n in (4,6,8):
    if length>=n:expected+=[[a,a+n]for a in sorted(set(range(0,length-n+1,2))|{length-n})]
   assert [g['window']for g in r['grid']]==expected
   best={c:{}for c in ('empty_only','competition')};ids=r['free']['token_ids'];ts=r['free']['frame_indices']
   for g in r['grid']:
    a,b=g['window'];p=sum(t<a for t in ts);gid=[q for q,t in zip(ids,ts)if a<=t<b]
    assert g['prefix_tokens']==p and g['free_ids']==gid and qs==set(g['masses'])
    # Recover normalized free substring exactly from pinned tokenizer.
    ft=''.join(tokens[q]for q in gid).replace('▁',' ').strip()
    for q,v in g['masses'].items():
     den=max([g['empty']]+[x for w,x in g['masses'].items()if w!=q]+([g['free_mass']]if gid and ft!=q else []))
     e=v-g['empty'];c=v-den;assert c<=e
     for arm,s in [('empty_only',e),('competition',c)]:
      prev=best[arm].get(q)
      if prev is None or s>prev['score']:best[arm][q]=dict(score=s,window=[a,b],mass=v,empty=g['empty'],free_mass=g['free_mass'],free_text=ft)
     counts['score_checks']+=2
    counts['windows']+=1
   assert best==r['top'];counts['query_checks']+=16;counts['rows']+=1
  assert counts['windows']==R['windows'];results[split]=counts
 print(results);(P/'audit-aggregate.json').write_text(json.dumps(dict(scope='Full independent arithmetic and manifest replay, not fresh inference.',splits=results),indent=2)+'\n')
tokens={int(s.rsplit(' ',1)[1]):s.rsplit(' ',1)[0]for s in (P.parent/'v1320_grounded/assets/tdt/tokens.txt').read_text().splitlines()}
if __name__=='__main__':main()
