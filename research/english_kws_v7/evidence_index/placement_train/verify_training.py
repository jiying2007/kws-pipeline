"""Fail closed on schedule, split provenance, seam pairing or model identity."""
from pathlib import Path
import json,hashlib,collections
P=Path(__file__).resolve().parent;D=P.parent/'v1348_owned_body'
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 d=J(D/'manifest.json');t=J(P/'features-receipt.json');s=J(P/'schedule.json');train={p['pair'] for p in d['pairs']if p['split']=='TRAIN'};roots={p['pair']:p['root']for p in d['pairs'] if p['split']=='TRAIN'}
 if len(s)!=384 or set(map(int,t['endpoints']))!=train:raise ValueError('TRAIN split or budget')
 keys={}
 for r in t['rows']:
  k=r['pair'],r['mode'],r['cond'],r['role']
  if r['pair']not in train or k in keys:raise ValueError('feature identity')
  keys[k]=r
 for p in train:
  for c in ('clean','white5'):
   a,b=(keys[p,'seam',c,i]for i in (0,1));sp=keys[p,'splice',c,0]
   if a['pcm_sha']!=b['pcm_sha']or a['hidden_sha']!=b['hidden_sha']or a['noise_sha']!=sp['noise_sha']or a['gain']!=sp['gain']:raise ValueError('seam/noise identity')
 for batch in s:
  if len(batch)!=8 or any(p not in train for p,*_ in batch)or collections.Counter(roots[p]for p,*_ in batch)!={'piper':4,'kitten':4}:raise ValueError('schedule balance')
 for arm in ('intact','splice','mixed'):
  f=J(P/(arm+'-fit.json'))
  if f['updates']!=384 or f['pair_instances']!=3072 or f['manifest_sha']!=sha(D/'manifest.json') or f['schedule_sha']!=sha(P/'schedule.json')or f['features_sha']!=sha(P/'features-receipt.json')or f['head_sha']!=sha(P/(arm+'-head.pt')):raise ValueError('training evidence')
 print('PASS',len(keys),'features',len(train),'TRAIN pairs',len(s),'steps/arm',len(s)*3,'total actual updates')
if __name__=='__main__':main()
