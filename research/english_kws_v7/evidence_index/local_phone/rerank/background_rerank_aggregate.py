"""Diagnostic matched error budgets on TRAIN only. No model/product threshold fitting."""
from pathlib import Path
import sys,json,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text())
TH=[.025,.05,.075,.1,.125,.15,.175,.2,.225,.25,.275,.3,.35,.4,.45,.5,.6,.7,.8,.9,1.]
BUDGET=[0,1,5,10,20,40,80,160]
def main():
 d=J(P/'panel-receipt.json');z=np.load(P/'trace.npz');z2=np.load(P/'background-rerank-trace.npz');r2=J(P/'background-rerank-receipt.json');g={};panels=collections.defaultdict(lambda:collections.defaultdict(dict));events={};cross={}
 for k,r in d['groups'].items():
  panel,root,co=k.split('|');ends=z[k+'|ends'];q=r['queries'];keys=r['keys'];ints=r['intents'];raw=z[k+'|raw'];a=z2[k+'|bg_first'];b=z2[k+'|bg_rerank'];j=z[k+'|raw_bin'];l=z2[k+'|bg_bin'];S=np.array([len(v)==3 for v in q]);valid=raw>-1e5
  if (b+1e-10<a).any():raise ValueError('monotonic')
  timely=np.zeros_like(raw,dtype=bool)
  for u,st,en in ints:timely[:,keys.index(u)]|=(ends*160>=en)&(ends*160<=en+8000)
  v=(a<np.log(.2))&(b>=np.log(.2));flip=(j!=l)&valid
  cross[k]=dict(valid_short_cells=int((valid&S[None,:]).sum()),duration_flips=int(flip.sum()),score_increases=int(((b-a)>1e-9).sum()),crosses_02=int(v.sum()),timely_expected_crosses_02=int((v&timely).sum()),other_crosses_02=int((v&~timely).sum()),max_delta=float((b-a).max()))
  g[k]={}
  for mode,s in [('raw_first',a),('rerank',b)]:
   g[k][mode]={}
   for t in TH:
    ev=callbacks(s,ends,keys,np.log(t));c=dict(match(ev,ints));g[k][mode][str(t)]=c
    if t==.2:events[k,mode]=set(tuple(x)for x in ev)
    v0=panels[panel][mode].setdefault(str(t),collections.Counter());v0.update(c)
  a0=events[k,'raw_first'];b0=events[k,'rerank'];cross[k]['callback_exact_add_02']=len(b0-a0);cross[k]['callback_exact_remove_02']=len(a0-b0)
 def select(table,budget):
  options=[(v.get('matched',0),-v.get('false',0),float(t))for t,v in table.items()if v.get('false',0)<=budget]
  return str(max(options)[2])if options else None
 compare={}
 for p,modes in panels.items():
  comp={}
  for bud in BUDGET:
   v={}
   for mode,table in modes.items():
    th=select(table,bud);v[mode]=dict(threshold=th,metrics=table.get(th)if th else None)
    if p=='DEV_A'and th:v[mode]['DEV_B_same_threshold']=panels['DEV_B'][mode][th]
   comp[str(bud)]=v
  compare[p]=comp
 out=dict(scope='frozen TRAIN diagnostic only; prespecified cut grid and error budgets; DEV_A threshold applied without retune to disjoint TRAIN lexical DEV_B, neither independent acceptance',forwards=r2['actual_forwards'],shared_partitions=r2['shared_partitions'],cross=cross,panels=panels,budgets=compare,groups=g,thresholds=TH)
 (P/'background-rerank-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
