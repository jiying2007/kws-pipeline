"""Fresh board, separate body/carrier edits and fixed released windows. No tuning LOCKED."""
import sys,collections,json,time,numpy as np,torch
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1373_factorial';sys.path[:0]=[str(B),str(R/'v1374_ctc')]
from train_margin import load_init,J,sha,H,extract,ids,contains
from eval_ax import greedy,edit
from proposal import near_mask
from ctc_mass import released
from fast_mass import mass,score_windows
from admit_context import ref
ROOTS=('piper','kitten','flite')
def edits(ref,hyp,lo,hi):
 """Deterministic DP tie priority diagonal then deletion then insertion.
 Insertions at exactly a body/flank boundary are ambiguous, not allocated."""
 n,m=len(ref),len(hyp);d=np.zeros((n+1,m+1),int);d[:,0]=np.arange(n+1);d[0,:]=np.arange(m+1)
 for i in range(1,n+1):
  for j in range(1,m+1):d[i,j]=min(d[i-1,j-1]+(ref[i-1]!=hyp[j-1]),d[i-1,j]+1,d[i,j-1]+1)
 a=collections.Counter();i=n;j=m
 while i or j:
  if i and j and d[i,j]==d[i-1,j-1]+(ref[i-1]!=hyp[j-1]):
   if ref[i-1]!=hyp[j-1]:a[('body'if lo<=i-1<hi else'carrier')+'_sub']+=1
   i-=1;j-=1
  elif i and d[i,j]==d[i-1,j]+1:a[('body'if lo<=i-1<hi else'carrier')+'_del']+=1;i-=1
  else:
   assert j and d[i,j]==d[i,j-1]+1
   a[('ambiguous'if i in (lo,hi) else 'body'if lo<i<hi else'carrier')+'_ins']+=1;j-=1
 assert sum(a.values())==d[-1,-1]
 return dict(a)
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);A={};D={};sel=J(P/'selection.json')
 for rt in ROOTS:
  d=J(P/rt/'check-manifest.json');f=P/rt/'check-audio.npz';assert sha(f)==d['audio_sha'];z=np.load(f)
  for r in d['rows']:
   if r['split']=='TRAIN':continue
   k=(rt,r['pcm_key']);y=z[r['pcm_key']];assert H(y)==r['pcm_sha'];A[k]=y;D[k]=r
 rows=[];streams=[];t=time.monotonic();cells=0;forwards=0;bank={ids(q)for f in sel['families'] for q in f['phones']}
 arms=['base']+[x for x in ('control','occurrence','timing')if (P/(x+'-model.pt')).exists()]
 for arm in arms:
  net,mu,sd,_=load_init();net=net.trunk.eval();f=(B/'sequence_ax-model.pt')if arm=='base'else(P/(arm+'-model.pt'));assert sha(f)==J(f.with_name(f.name.replace('-model.pt','-fit.json')))['sha'];net.load_state_dict(torch.load(f,weights_only=True))
  def infer(y):
   with torch.no_grad():p=torch.softmax(net(torch.tensor((extract(y)-mu)/sd)[None]),-1)[0].numpy().astype(float)
   return p/p.sum(1,keepdims=True)
  for k,r in D.items():
   p=infer(A[k]);forwards+=1;pre,q,post=ref(r);full=pre+q+post;fo=ids(r['qs'][1-r['role']]);absent=next(x for x in sorted(bank)if len(x)==len(q)and x!=fo and not contains(full,x));g=tuple(x[0]for x in greedy(p));rec=dict(arm=arm,root=r['root'],split=r['split'],condition=r['condition'],panel=r['panel'],phrase_pos=r['phrase_pos'],key=str(k),qualified=r['qualified'],body_n=len(q),carrier_n=len(pre+post),whole_edits=edit(g,full),parts=edits(full,g,len(pre),len(pre+q)),greedy_word=contains(g,q))
   if r['span'] is not None:
    lo=max(0,int(np.ceil((r['span'][0]+r['mark_offset']+640)/160))-1);hi=min(len(p),int(np.ceil((r['span'][1]+r['mark_offset']+640)/160))-1);w=released(len(p),len(q));n=near_mask(w[:,0],w[:,1],lo,hi) if len(w)else np.zeros(0,bool)
    rec['body_edits']=edit(tuple(x[0]for x in greedy(p[lo:hi])),q)
    if n.any()and(~n).any():
     z=np.stack([score_windows(p,x,w)for x in (q,fo,absent)],1);cells+=len(w)*3
     rec['release']={}
     for i,name in enumerate(('exact','contains')):
      peak=z[n,0,i].max();other=z[:,1:,i].max();off=z[~n,0,i].max();rec['release'][name]=dict(same=bool(peak>z[np.flatnonzero(n)[z[n,0,i].argmax()],1:,i].max()),wrong=bool(peak>other),off=bool(peak>off),joint=bool(peak>max(other,off)))
   rows.append(rec)
  # Same frozen ordered utterance streams; scan nominal cross-joins for unintended paths.
  for split in ('CAL','LOCKED'):
   queries=sorted({ids(q)for r in sel['families']if r['split']==split and r['intent']for q in r['phones']})
   for rt in ROOTS:
    for co in ('clean','white5'):
     for panel in ('familiar','novel'):
      keys=[k for k,r in D.items()if(r['root'],r['split'],r['condition'],r['panel'])==(rt,split,co,panel)]
      rng=np.random.default_rng(1375);keys=[keys[i]for i in rng.permutation(len(keys))];wav=[];off=0;truth=[];path=[];expected=set();unknown=0
      for k in keys:
       r=D[k];y=A[k];pre,q,post=ref(r)
       if r['intent']:
        expected.add((len(path)+len(pre),q))
        if r['span'] is None:unknown+=1
        else:truth.append((q,(off+r['span'][0]+r['mark_offset']+640)/160-1,(off+r['span'][1]+r['mark_offset']+640)/160-1))
       path.extend(pre+q+post);pad=(-len(y))%160;wav.append(np.pad(y,(0,pad)));off+=len(y)+pad
      # nominal full phone path collision scan (cross-joins deliberately conservative)
      found={(i,q)for q in queries for i in range(len(path)-len(q)+1)if tuple(path[i:i+len(q)])==q};accidental=len(found-expected)
      p=infer(np.concatenate(wav));forwards+=1;peaks={}
      for q in queries:
       w=released(len(p),len(q));z=score_windows(p,q,w)[:,:2];cells+=len(w);m=[near_mask(w[:,0],w[:,1],lo,hi)for u,lo,hi in truth if u==q];good=np.logical_or.reduce(m)if m else np.zeros(len(w),bool)
       peaks[str(q)]=dict(pos=[z[n].max(0).tolist() if n.any()else None for n in m],neg=z[~good].max(0).tolist())
      streams.append(dict(arm=arm,split=split,root=rt,condition=co,panel=panel,intents=len(truth),unknown=unknown,seconds=off/16000,accidental=accidental,peaks=peaks))
  print(arm,len(rows),len(streams),cells,time.monotonic()-t,flush=True)
  (P/'private-eval.json').write_text(json.dumps(rows,separators=(',',':'))+'\n');(P/'private-streams.json').write_text(json.dumps(streams,separators=(',',':'))+'\n')
 agg={};gates={}
 for arm in arms:
  for rt in ROOTS:
   for sp in ('CAL','LOCKED'):
    for co in ('clean','white5'):
     for panel in ('familiar','novel'):
      a=[r for r in rows if (r['arm'],r['root'],r['split'],r['condition'],r['panel'])==(arm,rt,sp,co,panel)and r['qualified']]
      out=collections.Counter()
      for r in a:out.update(r['parts'])
      ag=dict(n=len(a),body_n=sum(r['body_n']for r in a),carrier_n=sum(r['carrier_n']for r in a),whole_edits=sum(r['whole_edits']for r in a),parts=dict(out),body_oracle_edits=sum(r.get('body_edits',0)for r in a),body_oracle_n=sum('body_edits'in r for r in a),greedy_word=sum(r['greedy_word']for r in a),release_n=sum('release'in r for r in a))
      for name in ('exact','contains'):
       ag[name]={k:sum(r['release'][name][k]for r in a if 'release'in r)for k in ('same','wrong','off','joint')}
      agg['|'.join((arm,rt,sp,co,panel))]=ag
  for i,name in enumerate(('exact','contains')):
   cal=[s for s in streams if s['arm']==arm and s['split']=='CAL'and not s['accidental']and not s['unknown']]
   th=max(v['neg'][i]for s in cal for v in s['peaks'].values())if cal else None
   for s in streams:
    if s['arm']!=arm:continue
    k='|'.join([name]+[s[x]for x in ('arm','root','split','condition','panel')]);gates[k]={a:b for a,b in s.items()if a not in ('arm','root','split','condition','panel','peaks')};gates[k].update(threshold=th,covered=sum(p is not None and p[i]>th for z in s['peaks'].values()for p in z['pos'])if th is not None else None,negative_queries=sum(z['neg'][i]>th for z in s['peaks'].values())if th is not None else None)
 (P/'eval-aggregate.json').write_text(json.dumps(dict(scope='synthetic fresh word/voice/context board; nominal alignment and join audit; continuous score peaks not callbacks or FAR',forwards=forwards,cells=cells,groups=agg,gates=gates,seconds=time.monotonic()-t),indent=2)+'\n')
if __name__=='__main__':main()
