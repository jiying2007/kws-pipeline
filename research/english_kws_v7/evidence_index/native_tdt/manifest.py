"""Frozen pair-balanced training subset; no held rows for fit."""
import collections,json,sys,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_vocab_migration'));from vocab_migration import encode
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 rows=[];vocab=J(P/'design.json')['new_vocab']
 def add(folder,dataset,rr,train):
  D=J((R/'v1327_context_diversity'if dataset in ('HH','TH')else folder)/'design.json');fam={r['family']:r for r in D['families']}
  for r in rr:
   i=r['body_index'];row=dict(r,folder=folder.name,dataset=dataset,train=train,id=dataset+':'+r['key'],y=encode(r['phones'],vocab),body_ids=encode(r['parts'][i],vocab),foil_ids=encode(fam[r['family']]['phones'][1-r['role']],vocab))
   rows.append(row)
 def get(folder,split=None):
  return [r for r in J(folder/'board.json')['rows']if r['arm']=='original' and (split is None or r['split']==split)]
 def subset(rr,per):
  g=collections.defaultdict(dict)
  for r in rr:g[r['family']].setdefault(r['pair'],[]).append(r)
  out=[]
  for family,groups in sorted(g.items()):
   a=sorted(groups.values(),key=lambda z:(z[0]['root'],z[0]['source'],z[0]['carrier']));roots={q[0]['root']for q in a};assert roots=={'kitten','piper'}
   for root in sorted(roots):
    q=[z for z in a if z[0]['root']==root];q=sorted(q,key=lambda z:(z[0]['carrier'],z[0]['source']))
    if per==1:chosen=[q[(family+(root=='piper'))%len(q)]]
    else:
     chosen=[]
     for ci in (0,1):
      b=[z for z in q if z[0]['carrier']==ci];chosen.append(b[(family+ci)%len(b)])
    out+=sum(chosen,[])
  return out
 A=R/'v1320_grounded';B=R/'v1326_broad_phone';C=R/'v1327_context_diversity';D=R/'v1328_band_snr'
 add(A,'base',subset(get(A),2),True);add(B,'broad',get(B,'broad'),True);add(C,'other',subset(get(C,'other'),1),True)
 for s in ('HH','TH'):add(D,s,subset(get(D,s),1),True)
 # V1328 TRAIN families inherited from V1327 design, not V1328 fresh held design.
 # Replace phonetic lookup for HH/TH explicitly from inherited row definitions.
 # The caller below uses C's design for those family IDs; no new held path enters selection.
 add(R/'v1321_transfer_pilot','transfer',get(R/'v1321_transfer_pilot'),False)
 for s in ('held_HH','held_TH'):add(P,s,get(P,s),False)
 assert len(rows)==680
 assert len({r['id']for r in rows})==len(rows)
 q={tuple(r['body_ids'])for r in rows if r['dataset'].startswith('held')}
 assert all(not any(z==tuple(r['y'][i:i+len(z)])for z in q for i in range(len(r['y'])-len(z)+1))for r in rows if r['train'])
 labels={x for r in rows if r['train']for x in r['y']};assert len(labels)==39
 (P/'manifest.json').write_text(json.dumps(dict(rows=rows,vocab=vocab,scope='TRAIN subset chosen only by source/family/carrier and fixed pair rule, all supported labels. Distinct held ordinary lexical paths excluded from fit.'),indent=2)+'\n')
 print(collections.Counter(r['dataset']for r in rows),len(labels))
if __name__=='__main__':main()
