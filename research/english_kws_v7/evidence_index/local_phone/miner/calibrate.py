"""Frozen score controls on two exposed TRAIN lexical panels.
Fit DEV_A only on episode-balanced, lexical absent or nominal completion windows;
evaluate DEV_B without any fit. Never use CHECK. No product posterior claims.
"""
from pathlib import Path
import sys,json,collections,hashlib,numpy as np
from scipy.optimize import minimize
from scipy.special import expit
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1357_rerank';B=R/'v1352_local_phone'
sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text())
def contains(seq,q):
 q=tuple(q);return any(tuple(seq[i:i+len(q)])==q for i in range(len(seq)-len(q)+1))
def fit(X,y,weight,separate):
 # Weight sums are equal for positive and negative; each query/clip episode gets equal mass.
 X=np.asarray(X);y=np.asarray(y);w=np.asarray(weight);w=w/w.sum()
 A=X if separate else X.sum(1,keepdims=True)
 def obj(t):
  p=A@t[:-1]+t[-1];err=expit(p)-y
  loss=np.sum(w*(np.logaddexp(0,p)-y*p))+.005*np.sum(t[:-1]**2)
  grad=np.r_[A.T@(w*err)+.01*t[:-1],np.sum(w*err)]
  return loss,grad
 a=np.r_[np.ones(A.shape[1]),2.]
 r=minimize(obj,a,jac=True,method='L-BFGS-B',bounds=[(0,None)]*A.shape[1]+[(None,None)],options={'maxiter':200,'ftol':1e-12})
 if not r.success or not np.isfinite(r.x).all():raise ValueError(r.message)
 return dict(a=float(r.x[0]),b=float(r.x[1]if separate else r.x[0]),d=float(r.x[-1]),loss=float(r.fun),iterations=int(r.nit))
def logits(r,c,coef):
 return coef['a']*r+coef['b']*c+coef['d']
def main():
 S=J(V/'selection.json');T=J(V/'panel-receipt.json');Z=np.load(V/'trace.npz');F=np.load(V/'background-trace.npz');D=J(B/'manifest.json')
 h=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 if h(V/'selection.json')!=T['selection_sha'] or h(V/'trace.npz')!=T['trace_sha'] or h(V/'background-trace.npz')!=J(V/'background-receipt.json')['trace_sha'] or S['source_manifest']!=h(B/'manifest.json'):raise ValueError('source identity')
 G={(r['pair'],r['condition'],r['role']):r for r in D['rows']if r['split']=='TRAIN'}
 examples=collections.defaultdict(list);groups={};counts=collections.Counter()
 for k,s in T['groups'].items():
  panel,root,co=k.split('|');ps=S['panels'][panel];rr=[(p,G[p['pairs'][root],co,i])for p in ps for i in (0,1)];rng=np.random.default_rng(135701);rr=[rr[i]for i in rng.permutation(len(rr))]
  ends=Z[k+'|ends'];raw=Z[k+'|raw'];bins=Z[k+'|raw_bin'];cond=F[k+'|bg_phone'];c=cond-raw
  lengths=np.array([len(q)for q in s['queries']]);n=np.take([4,6,8,10],bins)*lengths[None,:];starts=(ends[:,None]-n)*160;ee=ends*160;off=0
  groups[k]=(raw,c,raw>-1e5,ends,s)
  # Each query/clip episode obtains two possible representative endpoints: maxima of raw and bg_phone. Dedup.
  for p,r in rr:
   finish=off+r['samples'];expect=next(x['expected']for x in p['rows']if x['root']==root and x['role']==r['role']);body_end=off+r['span'][1]+r['mark_offset']
   for j,q in enumerate(s['queries']):
    if contains(expect,q):
     if 2*p['family']+r['role']!=s['keys'][j] or not p['intent']:raise ValueError('collision')
     label=1;mask=(ee>=body_end)&(ee<=body_end+2560)
    else:label=0;mask=np.ones(len(ee),bool)
    mask&=(starts[:,j]>=off)&(ee<=finish)&(raw[:,j]>-1e5)
    if not mask.any():counts[panel+'|unsupported|'+str(label)]+=1;continue
    ix=sorted(set(int(np.argmax(np.where(mask,v[:,j],-1e6)))for v in (raw,cond)))
    for i in ix:
     examples[panel].append(dict(stratum='short'if len(q)==3 else'long',label=label,weight=1/len(ix),r=float(raw[i,j]),c=float(c[i,j])))
    counts[panel+'|episodes|'+str(label)]+=1
   off=finish+3200
  if off/16000!=s['seconds']:raise ValueError('stream length')
 # DEV_A only; class-balanced, each episode weighting. Separate length strata for both controls.
 models={};forarms=('scalar','separate')
 for arm in forarms:
  models[arm]={}
  for st in ('short','long'):
   rows=[r for r in examples['DEV_A']if r['stratum']==st];x=[[r['r'],r['c']]for r in rows];y=np.array([r['label']for r in rows]);w=np.array([r['weight']for r in rows])
   if not (y==1).any()or not (y==0).any():raise ValueError('fit support')
   w=np.where(y==1,w/w[y==1].sum(),w/w[y==0].sum());models[arm][st]=fit(x,y,w,arm=='separate')
 cuts=(.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9,.95,1.)
 panel_stats=collections.defaultdict(lambda:collections.defaultdict(collections.Counter));sparsechecks=0
 for k,(raw,c,valid,ends,s)in groups.items():
  panel=k.split('|')[0];length=np.array([len(q)for q in s['queries']]);score={}
  for arm in forarms:
   log=np.full_like(raw,-1e6);upper=log.copy()
   for st in ('short','long'):
    j=np.flatnonzero((length==3)==(st=='short'));co=models[arm][st]
    log[:,j]=logits(raw[:,j],c[:,j],co);upper[:,j]=co['a']*raw[:,j]+co['d']
   log[~valid]=-1e6;upper[~valid]=-1e6
   if (log>upper+1e-9).any():raise ValueError('upper bound')
   for cut in cuts:
    th=1000. if cut==1. else np.log(cut/(1-cut))
    ev=callbacks(log,ends,s['keys'],th);ev2=callbacks(np.where(upper>=th,log,-1e6),ends,s['keys'],th)
    if ev!=ev2:raise ValueError('sparse callback mismatch')
    sparsechecks+=1;panel_stats[panel][arm+'|'+str(cut)].update(match(ev,s['intents']))
  for cut in (.1,.15,.2,.275,.4,1.):
   sc=raw+c;panel_stats[panel]['old|'+str(cut)].update(match(callbacks(sc,ends,s['keys'],np.log(cut)),s['intents']))
 budgets={}
 for bud in (0,1,5,10,20):
  budgets[str(bud)]={}
  for arm in ('old',)+forarms:
   opt=[(r['matched'],-r['false'],float(k.split('|')[1]),k)for k,r in panel_stats['DEV_A'].items()if k.startswith(arm+'|')and r['false']<=bud]
   if not opt:continue
   k=max(opt)[-1];budgets[str(bud)][arm]=dict(cut=k.split('|')[1],A=panel_stats['DEV_A'][k],B=panel_stats['DEV_B'][k])
 out=dict(scope='frozen encoder, TRAIN DEV_A fit and disjoint exposed DEV_B readout; balanced diagnostic score not deployed posterior',models=models,counts=counts,examples={k:len(v)for k,v in examples.items()},sparsechecks=sparsechecks,panels=panel_stats,budgets=budgets)
 (P/'calibration-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(models,counts,budgets,flush=True)
if __name__=='__main__':main()
