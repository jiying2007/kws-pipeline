"""Exposed V1337 frozen posteriors only. All cuts retrospective, no streaming claim."""
import sys,json,hashlib,collections,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1337_joint_word';sys.path[:0]=[str(R/'v1338_ordered_evidence'),str(R/'v1277_joint')]
from ordered import substring_mass
from nested import exact_sequence_mass,nested_partition
from timit_contract import phones,CLOSURE
J=lambda p:json.loads(p.read_text())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 d=J(V/'design.json');rec=J(V/'timit-receipt.json');v=J(R/'v1277_joint/timit/vocab.json');board={r['key']:r for r in J(V/'board.json')['rows']};Z=np.load(V/'timit-post.npz');assert sha(V/'timit-post.npz')==rec['archive_sha']
 blank=v['[PAD]'];ign=tuple(v[x] for x in CLOSURE.values());ids=lambda s:tuple(v[x]for x in phones(s));out=[]
 for r in rec['rows']:
  z=Z[r['key']];assert hashlib.sha256(z.tobytes()).hexdigest()==r['posterior_sha']; b=board[r['key']];assert b['pcm_sha']==r['pcm_sha'];f=d['families'][r['family']];q0,q1=[ids(s)for s in f['phones']];assert q1[:len(q0)]==q0
  following=ids(f['follower_phones'][r['onset']].split());cent=200+320*np.arange(len(z));start,end=r['spans']['local'];fa,fb=r['spans']['full'];
  spans={'local':(start,end),'full':(fa,fb),'oracle_body':tuple(b['body_interval']),'oracle_two':tuple(b['two_interval'])}
  for ms in (80,160,320):spans[f'local_plus{ms}']=(start,min(len(z)*320+200,end+ms*16))
  for span,(a,c) in spans.items():
   p=np.exp(z[(cent>=a)&(cent<c)].astype(float));p/=p.sum(1,keepdims=True)
   s0,s1=[substring_mass(p,x,blank,ign)[0]for x in (q0,q1)];part=nested_partition(s0,s1)
   e0,e1=[exact_sequence_mass(p,x,blank,ign)for x in (q0,q1)];whole=[e0,e1,max(0,1-e0-e1)]
   a0,a1=[exact_sequence_mass(p,x+following,blank,ign)for x in (q0,q1)];phrase=[a0,a1,max(0,1-a0-a1)]
   out.append(dict(key=r['key'],group=r['group'],family=r['family'],role=r['role'],onset=r['onset'],condition=r['condition'],root=r['root'],span=span,frames=len(p),bounds=[a,c],substring=[s0,s1],partition=part,exact_body=whole,exact_known_following=phrase))
 def aggregate(rows):
  a={}
  for met in ('substring','partition','exact_body','exact_known_following'):
   s=collections.Counter();s['n']=len(rows)
   for r in rows:
    x=r[met];role=r['role'];right=x[role];wrong=x[1-role];s['correct_over_sibling']+=int(right>wrong+1e-10);s['right_pass']+=int(right>.5);s['wrong_pass']+=int(wrong>.5);s['right_only']+=int(right>.5 and wrong<=.5);s['both']+=int(right>.5 and wrong>.5);s['neither']+=int(right<=.5 and wrong<=.5)
   a[met]=dict(s)
  return a
 agg={}
 for span in spans:
  for c in ('clean','white5'):
   for onset in (0,1):
    for role in (0,1):
     rr=[r for r in out if r['span']==span and r['condition']==c and r['onset']==onset and r['role']==role];agg[f'{span}|{c}|{onset}|{role}']=aggregate(rr)
  for c in ('clean','white5'):
   rr=[r for r in out if r['span']==span and r['condition']==c];agg[f'{span}|{c}|all']=aggregate(rr)
 A=dict(rows=len(out),queries=len(out)*6,source_receipt_sha=sha(V/'timit-receipt.json'),source_archive_sha=sha(V/'timit-post.npz'),scope='Retrospective exposed V1337 offline teacher posteriors, no fitted thresholds or new synthesis/inference. Oracle interval and follower known only in diagnostic. P(base without extension) is not lexical base.',results=agg)
 (P/'aggregate.json').write_text(json.dumps(A,indent=2)+'\n');(P/'receipt.json').write_text(json.dumps({'rows':out},separators=(',',':'))+'\n')
 for key,a in agg.items():
  if key.endswith('|all') or key.startswith(('local|','full|')):print(key, ' '.join(f'{k}:{v["right_pass"]}/{v["wrong_pass"]}/{v["right_only"]}({v["correct_over_sibling"]})'for k,v in a.items()))
if __name__=='__main__':main()
