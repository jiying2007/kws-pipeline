from pathlib import Path
import json,collections,hashlib,ast
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text())
def main():
 a=J(P/'new-feature-receipt.json');b=J(P/'ax-feature-receipt.json');assert len(a)==len(b)==316
 change=collections.Counter()
 for x,y in zip(a,b):
  assert {k:v for k,v in x.items()if k!='ctc'}=={k:v for k,v in y.items()if k!='ctc'}
  if x['ctc']!=y['ctc']:
   assert not x['ctc'] and y['ctc'] and x['root']=='flite';change[x['root']]+=1
 assert (P/'balanced-schedule.json').read_bytes()==(P/'ax-schedule.json').read_bytes();s=J(P/'balanced-schedule.json');draw=collections.Counter()
 receipt=J(P/'feature-receipt.json')['rows'];old={ast.literal_eval(x['key'])[0]:x['root']for x in receipt}
 unique=collections.defaultdict(set)
 for batch in s:
  for p in batch:
   p=tuple(p);root=('new_'+p[0][6:])if p[0].startswith('v1373_') else 'old_'+old[p];draw[root]+=1;unique[root].add(p)
 print('changed',dict(change),'draws',dict(draw),'unique',{k:len(v)for k,v in unique.items()})
 d=dict(scope='actual schedule all three arms parity; prospective TRAIN-only carrier AX CTC inclusion, no feature/CE label changes',ctc_new_views=dict(change),draws=draw,unique_pairs={k:len(v)for k,v in unique.items()},schedule_sha=hashlib.sha256((P/'balanced-schedule.json').read_bytes()).hexdigest());(P/'schedule-aggregate.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
