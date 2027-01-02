"""Diagnostic matched error budgets on TRAIN only. No model/product threshold fitting."""
from pathlib import Path
import sys,json,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text())
TH=[.025,.05,.075,.1,.125,.15,.175,.2,.225,.25,.275,.3,.35,.4,.45,.5,.6,.7,.8,.9,1.]
BUDGET=[0,1,5,10,20,40,80,160]
def main():
 d=J(P/'panel-receipt.json');z=np.load(P/'trace.npz');zz=np.load(P/'background-trace.npz');bg=J(P/'background-receipt.json');g={};panels=collections.defaultdict(lambda:collections.defaultdict(dict));events={};cross={}
 for k,r in d['groups'].items():
  panel,root,co=k.split('|');ends=z[k+'|ends'];q=r['queries'];keys=r['keys'];ints=r['intents'];raw=z[k+'|raw'];a=z[k+'|raw_first'];b=z[k+'|rerank'];j=z[k+'|raw_bin'];l=z[k+'|rerank_bin'];S=np.array([len(v)==3 for v in q]);valid=raw>-1e5
  if (b+1e-10<a).any()or not np.array_equal(a[:,~S],b[:,~S]):raise ValueError('monotonic')
  timely=np.zeros_like(raw,dtype=bool)
  for u,st,en in ints:timely[:,keys.index(u)]|=(ends*160>=en)&(ends*160<=en+8000)
  f=zz[k+'|free'];bc=zz[k+'|bg_frame'];bp=zz[k+'|bg_phone'];v=valid
  cross[k]=dict(valid_queries=int(v.sum()),bg_frame_median_penalty=float(np.median((bc-raw)[v])),bg_phone_median_penalty=float(np.median((bp-raw)[v])),bg_frame_high_02=int((bc>=np.log(.2)).sum()),bg_phone_high_02=int((bp>=np.log(.2)).sum()),raw_high_02=int((raw>=np.log(.2)).sum()),timely_raw_high_02=int(((raw>=np.log(.2))&timely).sum()),timely_bg_frame_high_02=int(((bc>=np.log(.2))&timely).sum()),timely_bg_phone_high_02=int(((bp>=np.log(.2))&timely).sum()))
  g[k]={}
  for mode,s in [('raw',raw),('raw_first',a),('bg_frame',bc),('bg_phone',bp)]:
   g[k][mode]={}
   for t in TH:
    ev=callbacks(s,ends,keys,np.log(t));c=dict(match(ev,ints));g[k][mode][str(t)]=c
    if t==.2:events[k,mode]=set(tuple(x)for x in ev)
    v0=panels[panel][mode].setdefault(str(t),collections.Counter());v0.update(c)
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
 out=dict(scope='frozen TRAIN diagnostic only; prespecified cut grid and error budgets; DEV_A threshold applied without retune to disjoint TRAIN lexical DEV_B, neither independent acceptance',forwards=bg['actual_forwards'],shared_partitions=bg['shared_partitions'],cross=cross,panels=panels,budgets=compare,groups=g,thresholds=TH)
 (P/'background-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
