"""Frozen hidden12 on exposed V1322 board: local onset/tail and matched-length carrier competition.
All timing uses offline nominal duration proposals; never physical callbacks or FAR.
"""
import json, hashlib, collections
from pathlib import Path
import numpy as np, torch
P=Path(__file__).resolve().parent; R=P.parent; N=R/'v1322_new_board'; V=R/'v1322_readout'
J=lambda p:json.load(open(p)); H=lambda a:hashlib.sha256(a.tobytes()).hexdigest(); sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def collapse(z):
 return [int(v) for i,v in enumerate(z) if v!=0 and (i==0 or z[i-1]!=v)]
def contains(s,q):
 return any(s[i:i+len(q)]==q for i in range(len(s)-len(q)+1))
def distance(a,b):
 d=list(range(len(b)+1))
 for x in a:
  e=[d[0]+1]
  for j,y in enumerate(b):e.append(min(d[j+1]+1,e[-1]+1,d[j]+(x!=y)))
  d=e
 return d[-1]
def segment(pr,end,a,b,pad=1280):
 # Frame center of 400 sample convolution; full model is offline.
 centers=200+320*np.arange(len(pr))
 ids=np.where((centers>=a-pad)&(centers<b+pad))[0]
 if not len(ids) or ids[0]<len(ids)+1:return None
 # Identical frame count, one-frame gap, no overlap with nominal body.
 before=np.arange(ids[0]-len(ids)-1,ids[0]-1)
 assert len(before)==len(ids) and before[-1]<ids[0] and centers[before[-1]]<a
 return ids,before
def ctc_logp(pr,q):
 l=torch.from_numpy(pr)
 return -float(torch.nn.functional.ctc_loss(l[:,None],torch.tensor(q,dtype=torch.long),torch.tensor([len(l)]),torch.tensor([len(q)]),blank=0,reduction='sum'))
def aggregate(rr):
 if not rr:return dict(n=0)
 q=collections.defaultdict(list)
 for r in rr:q[r['pair']].append(r)
 assert all(len(z)==2 for z in q.values())
 a={k:sum(bool(r[k]) for r in rr) for k in ('free_full','local_body','local_onset','local_tail','local_foil','local_relative','local_differs','query_beats_carrier','query_beats_blank','query_beats_unrelated','carrier_has_body')}
 return dict(n=len(rr),pairs=len(q),**a,pair_local_relative=sum(all(r['local_relative']for r in x)for x in q.values()),pair_local_body=sum(all(r['local_body']for r in x)for x in q.values()),median_edit=float(np.median([r['edit']for r in rr])),median_logp=float(np.median([r['target_logp']for r in rr])),median_foil_margin=float(np.median([r['foil_margin']for r in rr])),median_carrier_margin=float(np.median([r['carrier_margin']for r in rr])),median_blank_margin=float(np.median([r['blank_margin']for r in rr])),median_unrelated_margin=float(np.median([r['unrelated_margin']for r in rr])))
def main():
 torch.set_num_threads(1)
 checkpoint=V/'w2v_hidden12-model.pt';receipt=J(V/'readout-receipt.json')['results']['w2v_hidden12'];assert sha(checkpoint)==receipt['model_sha']
 voc=torch.load(checkpoint,weights_only=False)['vocab'];ix={x:i for i,x in enumerate(voc)}
 path=lambda p:[ix[x.rstrip('012')]for x in p]
 board=J(N/'board.json');design=J(N/'design.json');rec=J(N/'readout-new-receipt.json')['rows']['w2v_hidden12'];lookup={r['key']:r for r in rec}
 z=np.load(N/'w2v_hidden12-post.npz');rows=[]
 for r in board['rows']:
  k=r['key'];pr=z[k];assert H(pr)==lookup[k]['posterior_sha'];assert np.isfinite(pr).all()
  body=path(r['parts'][r['body_index']]);foil=path(design['families'][r['family']]['phones'][1-r['role']])
  # length-matched alternative from other contrast/family when available, otherwise a deterministic phone permutation.
  others=[path(p)for f in design['families']if f['family']!=r['family']for p in f['phones']if len(p)==len(body)]
  others=[q for q in others if q!=body and q!=foil]
  if not others:others=[body[::-1]]  # explicitly synthetic reverse-phone path, not a real unrelated word
  fallback=not any(len(p)==len(body)and path(p)!=body and path(p)!=foil for f in design['families']if f['family']!=r['family']for p in f['phones'])
  assert all(q!=body and q!=foil for q in others)
  a,b=r['body_interval'];s=segment(pr,r['physical_release'],a,b)
  if s is None:raise ValueError('no matched background interval for '+k)
  idx,bg=s;loc=pr[idx];car=pr[bg];g=collapse(loc.argmax(1));g0=collapse(car.argmax(1));t=ctc_logp(loc,body);f=ctc_logp(loc,foil);c=ctc_logp(car,body);blank=float(loc[:,0].sum());u=max(ctc_logp(loc,q)for q in others)
  assert np.isfinite([t,f,c,blank,u]).all()
  rows.append(dict(key=k,pair=r['pair'],family=r['family'],root=r['root'],condition=r['condition'],role=r['role'],covered=r['covered'],free_full=lookup[k]['unique'],frames=len(idx),body=body,local=g,carrier=g0,local_body=contains(g,body),local_onset=body[0]in g,local_tail=contains(g,body[1:]),local_foil=contains(g,foil),local_relative=t>f,local_differs=(t>f)!=lookup[k]['relative'],query_beats_carrier=t>c,query_beats_blank=t>blank,query_beats_unrelated=t>u,carrier_has_body=contains(g0,body),edit=distance(g,body),target_logp=t,foil_margin=t-f,carrier_margin=t-c,blank_margin=t-blank,unrelated_margin=t-u,synthetic_reverse_fallback=fallback,post_sha=H(pr)))
 groups={}
 for c in ('clean','5dB'):
  for group in (True,False):
   groups[c+'|'+str(group)]=aggregate([r for r in rows if r['condition']==c and r['covered']==group])
  for family in sorted({r['family']for r in rows}):
   groups[c+'|family'+str(family)]=aggregate([r for r in rows if r['condition']==c and r['family']==family])
 out=dict(scope='Frozen exposed marker-assisted offline diagnostic. +/-80ms grid crop; equal-frame preceding carrier within same utterance separated one frame. Neither independent exposure nor causal timing. Related alternatives restricted to equal length different family, reverse-phone fallback when unavailable. Full open word is prior global greedy unique; local occurrence may include carrier phones.',model_sha=sha(checkpoint),n=len(rows),reverse_fallback_rows=sum(r['synthetic_reverse_fallback']for r in rows),groups=groups)
 (P/'receipt.json').write_text(json.dumps(dict(out,rows=rows),indent=2)+'\n');(P/'aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:v for k,v in groups.items() if 'family'not in k},indent=2))
if __name__=='__main__':main()
