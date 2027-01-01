"""Independently replay all winner scores and mask expanded-window availability."""
import json,hashlib,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda v:hashlib.sha256(v.tobytes()).hexdigest()
def main():
 F=J(P/'frozen-cal.json');assert F['protocol_sha']==sha(P/'protocol.json')and F['cal_receipt_sha']==sha(P/'CAL-receipt.json');out={}
 for s in ('CAL','CHECK'):
  D=J(P/(s+'-receipt.json'));B=J(P/(s+'-board.json'));assert D['board_sha']==sha(P/(s+'-board.json'))and D['protocol_sha']==F['protocol_sha'];fa=P/(s+'-audio.npz');fe=P/(s+'-encoded.npz');assert sha(fa)==B['archive_sha']and sha(fe)==D['encoded_sha'];A=np.load(fa);Z=np.load(fe);rows=D['rows'];assert len(rows)==len(B['rows'])==80;C=collections.Counter()
  for r,b in zip(rows,B['rows']):
   key=r['key'];assert key==b['key']and H(A[key])==b['pcm_sha']==r['pcm_sha']and H(Z[key])==r['encoded_sha'];n=len(Z[key]);assert n==r['encoded_frames'];exp=[[a,a+k]for k in (4,6,8)if n>=k for a in sorted(set(range(0,n-k+1,2))|{n-k})];assert [g['window']for g in r['grid']]==exp
   tops={a:{}for a in ('compact','boundary','suffix','all_suffix')};ids=r['free']['token_ids'];ts=r['free']['frame_indices']
   for g in r['grid']:
    a,b=g['window'];assert g['prefix_count']==sum(t<a for t in ts)and g['free_ids']==[tok for tok,t in zip(ids,ts)if a<=t<b];base=g['base'];assert len(base)==8;ex=g['expanded'];assert (ex is not None)==(b+2<=n)
    C['windows']+=1;C['expanded_windows']+=ex is not None;C['fragment_windows']+=g['fragment']
    for q,x in base.items():
     den=max([g['empty']]+[v for w,v in base.items()if w!=q]+([g['free_mass']]if g['free_ids']and g['free_text']!=q else []));c=x-den;scores={'compact':c}
     if not(g['fragment']and g['free_text']==q):
      scores['boundary']=c
      if ex is not None:
       scores['suffix']=min(c,ex['base'][q]-ex['extension'][q]);scores['all_suffix']=min(c,ex['base'][q]-max(ex['extension'].values()))
       assert scores['all_suffix']<=scores['suffix']<=c
     for arm,v in scores.items():
      p=tops[arm].get(q)
      if p is None or v>p['score']:tops[arm][q]=dict(score=v,window=g['window'])
      C['score_replays']+=1
   assert tops==r['top'];C['rows']+=1
  assert C['windows']==D['counts']['windows'];out[s]=dict(C)
 (P/'audit-aggregate.json').write_text(json.dumps(dict(scope='Receipt arithmetic, audio/cache identity and no-end-window guard coverage; not new inference.',splits=out),indent=2)+'\n');print(out)
if __name__=='__main__':main()
