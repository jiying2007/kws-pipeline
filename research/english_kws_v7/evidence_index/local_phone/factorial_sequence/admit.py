"""Admission is pair-atomic within root: native exact body + independent clean lexical observer."""
from pathlib import Path
import json,hashlib,collections,numpy as np
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text());H=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 data=[];groups={};R={}
 for root in ('piper','kitten','flite'):
  q=P/root;d=J(q/'check-manifest.json');o=J(q/'observer-receipt.json');assert H(q/'check-audio.npz')==d['audio_sha'];rows=d['rows'];obs={r['key']:r for r in o['rows']};a=collections.defaultdict(list)
  for r in rows:
   if r['condition']=='clean':
    w=obs[r['pcm_key']];assert w['pcm_sha']==r['pcm_sha'];a[r['pair']].append((r,w))
  accept=set()
  for p,v in a.items():
   assert len(v)==2 and {r['role']for r,_ in v}=={0,1}
   good=all(r['qualified']and w['expected_only']for r,w in v)
   if good:accept.add(p)
   data.append(dict(root=root,pair=p,split=v[0][0]['split'],cell=v[0][0]['cell'],native=[r['qualified']for r,w in v],observer=[w['expected_only']for r,w in v],qualified=good))
  for split in ('TRAIN','CAL','LOCKED'):
   z=[r for r in data if r['root']==root and r['split']==split];v=[r for r in rows if r['split']==split and r['condition']=='clean'];n={r['pair']for r in v if r['pair']in accept}
   groups[root+'|'+split]=dict(pairs=len(z),native_pair=sum(all(r['native'])for r in z),observer_pair=sum(all(r['observer'])for r in z),admitted_pair=len(n),native_roles=sum(r['qualified']for r in v),observer_roles=sum(obs[r['pcm_key']]['expected_only']for r in v),cells=len({tuple(r['cell'])for r in z if r['qualified']}))
  R[root]=dict(assets=d['assets'],pcm_sha=d['audio_sha'],manifest_sha=H(q/'check-manifest.json'),observer_sha=H(q/'observer-receipt.json'),input_route=next(r['route']for r in rows))
 # Full factorial selection is not equivalent to admitted actual cell coverage. Retain all failures.
 report=dict(selection_sha=H(P/'selection.json'),roots=R,groups=groups,scope='pair-atomic native body + unprompted clean TDT; not phonetic truth or product qualification')
 (P/'admission-aggregate.json').write_text(json.dumps(report,indent=2)+'\n');(P/'private-admission.json').write_text(json.dumps(data,separators=(',',':'))+'\n');print(groups,flush=True)
if __name__=='__main__':main()
