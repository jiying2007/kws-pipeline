"""Verify coverage of positive query embeddings and frozen checkpoint rows."""
from pathlib import Path
import json,sys,collections,hashlib
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from head import Head
from local_model import PHONES
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def phones(q):return tuple(x.rstrip('012')for x in q.split())
def grams(q,n):return [q[i:i+n]for i in range(len(q)-n+1)]
def main():
 d=J(R/'v1348_owned_body/manifest.json');F=d['families'];tr=[phones(q)for f in F['TRAIN']for q in f[2:]];held=[phones(q)for f in F['LOCKED'][:3]for q in f[2:]]
 train=[set(g for q in tr for g in grams(q,n))for n in (1,2,3)];out=dict(train_phones=sorted(x[0]for x in train[0]),coverage={str(n):[sum(g in train[n-1]for q in held for g in grams(q,n)),sum(len(grams(q,n))for q in held)]for n in (1,2,3)},held=[dict(query=list(q),missing=sorted(p for p in set(q)if (p,)not in train[0]))for q in held])
 missing=[i for i,p in enumerate(PHONES)if (p,)not in train[0]]
 weights={}
 for a in ('intact','splice','mixed'):
  fp=R/'v1349_placement_train'/(a+'-head.pt');fit=J(fp.with_name(a+'-fit.json'))
  if sha(fp)!=fit['head_sha']:raise ValueError('head hash')
  z=torch.load(fp,weights_only=True)['phone.weight'].detach().numpy();weights[a]=z
 torch.manual_seed(1349);ini=Head().phone.weight.detach().numpy();factor=(1-.001*.01)**384
 out['missing_rows']=len(missing);out['missing_max_cross_head_difference']=max(float(np.max(abs(weights[a][missing]-weights['intact'][missing])))for a in weights);out['missing_max_vs_seed_decay']=max(float(np.max(abs(weights[a][missing]-ini[missing]*factor)))for a in weights);out['seen_max_cross_head_difference']=max(float(np.max(abs(weights[a][[i for i in range(39)if i not in missing]]-weights['intact'][[i for i in range(39)if i not in missing]])))for a in weights)
 (P/'audit-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main()
