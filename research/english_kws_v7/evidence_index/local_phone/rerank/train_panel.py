"""Fixed TRAIN-only two disjoint lexical panels; both share query length strata.
No new model fitting, no original CHECK use. Exact expected phone substring
collisions excluded by construction, not by acoustic scores."""
from pathlib import Path
import sys,json,collections,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1356_ownership';B=R/'v1352_local_phone'
sys.path[:0]=[str(V),str(R/'v1347_reciprocal')]
from mine import prior_model,ids,contains,C,J,sha,H,Local
from train_data import open_audio,extract
from torch.nn.functional import log_softmax
from runtime import callbacks,match
from rerank import evaluate
def select():
 d=J(B/'manifest.json');old=J(R/'v1350_query_coverage/manifest.json');car={(r['pair'],r['role']):r['carrier']for r in old['rows']if r['split']=='TRAIN'and r['condition']=='clean'}
 G=collections.defaultdict(dict);by=collections.defaultdict(lambda:collections.defaultdict(list))
 for r in d['rows']:
  if r['split']=='TRAIN':G[r['pair']][r['condition'],r['role']]=r
 for p,g in G.items():r=g['clean',0];by[r['family']][r['root']].append(p)
 rng=np.random.default_rng(1357);P0={}
 for f,roots in by.items():
  if len(roots)!=2:continue
  pp={rt:int(rng.choice(sorted(v)))for rt,v in roots.items()};qs=tuple(ids(q)for q in G[pp['piper']]['clean',0]['qs']);rows=[]
  for rt,p in pp.items():
   for i in (0,1):
    r=G[p]['clean',i];_,a,_,b=C['TRAIN'][car[r['original_pair'],i]];pre=ids(a.replace('|',' ').split());post=ids(b.split());rows.append(dict(pair=p,role=i,root=rt,expected=pre+qs[i]+post,body_offset=len(pre)))
  P0[f]=dict(family=f,qs=qs,rows=rows,pairs=pp)
 def valid(rs):
  bank={tuple(q):(p['family'],i)for p in rs if p['intent']for i,q in enumerate(p['qs'])}
  if len(bank)!=2*sum(p['intent']for p in rs):return False
  for p in rs:
   for r in p['rows']:
    for q,k in bank.items():
     seq=r['expected'];hits=[i for i in range(len(seq)-len(q)+1)if tuple(seq[i:i+len(q)])==q]
     if hits!=([r['body_offset']]if (p['family'],r['role'])==k else[]):return False
  return True
 panels={};used=set()
 for name in ('DEV_A','DEV_B'):
  selected=[]
  for intent in (True,False):
   for short in (True,False):
    c=[f for f,p in P0.items()if f not in used and (len(p['qs'][0])==3)==short and (short or 4<=len(p['qs'][0])<=6)]
    for _ in range(3):
     for f in rng.permutation(c):
      f=int(f)
      if f in used:continue
      p=dict(P0[f],intent=intent)
      if valid(selected+[p]):selected.append(p);used.add(f);break
     else:raise ValueError('not enough collision-free families')
  if len(selected)!=12 or not valid(selected):raise ValueError('panel')
  panels[name]=selected
 (P/'selection.json').write_text(json.dumps(dict(scope='two disjoint TRAIN panels, same-root lexical configs, fixed expected phone collision exclusion',source_manifest=sha(B/'manifest.json'),panels=panels),separators=(',',':'))+'\n')
 return d,G,panels
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d,G,panels=select();A=open_audio(d)
 if set(A)!=set(d['sources']):raise ValueError('source')
 _,mu,sd,b=prior_model();fp=V/'hard_compete-model.pt';f=J(V/'hard_compete-fit.json')
 if sha(fp)!=f['sha']or f['base']!=b:raise ValueError('fit')
 m=Local(64).eval();m.load_state_dict(torch.load(fp,weights_only=True))
 receipt={};arrays={};actual=0;maxpar=0;cells=collections.Counter()
 for name,ps in panels.items():
  keys=[];Q=[]
  for p in ps:
   if p['intent']:
    for i,q in enumerate(p['qs']):keys.append(2*p['family']+i);Q.append(list(q))
  for root in ('piper','kitten'):
   for co in ('clean','white5'):
    r=[(p,G[p['pairs'][root]][co,i])for p in ps for i in (0,1)];rng=np.random.default_rng(135701);r=[r[i]for i in rng.permutation(len(r))];parts=[];ints=[];offset=0
    for p,v in r:
     y=A[v['pcm_source']][v['pcm_key']]
     if H(y)!=v['pcm_sha']:raise ValueError('PCM')
     if p['intent']:
      a,z=v['span'];ints.append((2*p['family']+v['role'],int(round(a+v['mark_offset']+offset)),int(round(z+v['mark_offset']+offset))))
     parts.extend([y,np.zeros(3200,np.int16)]);offset+=len(y)+3200
    pcm=np.concatenate(parts);x=(extract(pcm)-mu)/sd
    with torch.no_grad():lp=log_softmax(m(torch.tensor(x)[None])[0],dim=-1).numpy()
    actual+=1;ends=np.arange(8,len(lp)+1,4);D=[evaluate(lp,q,ends)for q in Q];S={k:np.stack([v[k]for v in D],1)for k in ('raw','raw_first','rerank','raw_bin','rerank_bin')}
    # Exhaustive oracle parity checked on all endpoints for short queries.
    for q,v in zip(Q,D):
     if len(q)!=3:continue
     z=evaluate(lp,q,ends,False);delta=float(np.max(np.abs(v['rerank']-z['rerank'])));maxpar=max(maxpar,delta)
     if delta>1e-10 or not np.array_equal(v['rerank_bin'],z['rerank_bin']):raise ValueError('lazy parity')
     cells.update(valid=v['valid_cells'],lazy=v['evaluated_cells'],exhaustive=z['evaluated_cells'])
    group=name+'|'+root+'|'+co
    for k,v in S.items():arrays[group+'|'+k]=v
    arrays[group+'|ends']=ends;receipt[group]=dict(keys=keys,queries=Q,pcm_sha=H(pcm),intents=ints,seconds=len(pcm)/16000,windows=len(ends),short_queries=sum(len(q)==3 for q in Q),short_duration_cells=int(sum(v['valid_cells']for q,v in zip(Q,D)if len(q)==3)))
    print(group,len(ends),flush=True)
 fp=P/'trace.npz';np.savez_compressed(fp,**arrays);(P/'panel-receipt.json').write_text(json.dumps(dict(scope='TRAIN-only frozen model, two distinct lexical panels, same stream/parser/bank, no acceptance',model_sha=f['sha'],selection_sha=sha(P/'selection.json'),actual_forwards=actual,trace_sha=sha(fp),lazy_exhaustive_parity=maxpar,short_cells=cells,groups=receipt),indent=2)+'\n')
if __name__=='__main__':main()
