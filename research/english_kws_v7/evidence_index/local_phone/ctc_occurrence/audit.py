"""Exposed V1373 replay, exact and contains CTC. No threshold tuning."""
from pathlib import Path
import sys,json,collections,time,numpy as np,torch
P=Path(__file__).resolve().parent;B=P.parent/'v1373_factorial';sys.path.insert(0,str(B))
from eval_ax import expected,greedy,edit
from train_margin import load_init,J,sha,H,extract,ids,contains
from proposal import near_mask
from ctc_mass import released
from fast_mass import mass,score_windows
ROOTS=('piper','kitten','flite');ARMS=('frozen','dense','sequence','sequence_ax')
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);data={};audio={};sel=J(B/'selection.json')
 alllex={ids(q)for u in sel['families']for q in u['phones']}
 old=J(B.parent/'v1352_local_phone/manifest.json');alllex.update(ids(q)for r in old['rows']if r['split']=='TRAIN'for q in r['qs'])
 for root in ROOTS:
  d=J(B/root/'check-manifest.json');p=B/root/'check-audio.npz';assert sha(p)==d['audio_sha'];z=np.load(p)
  for r in d['rows']:
   if r['split']=='TRAIN':continue
   k=(root,r['pcm_key']);a=z[r['pcm_key']];assert H(a)==r['pcm_sha'];data[k]=r;audio[k]=a
 rows=[];t=time.monotonic();num=0
 for arm in ARMS:
  m,mu,sd,_=load_init();m=m.trunk.eval()
  if arm!='frozen':
   f=B/(arm+'-model.pt');assert sha(f)==J(B/(arm+'-fit.json'))['sha'];m.load_state_dict(torch.load(f,weights_only=True))
  for key,r in data.items():
   with torch.no_grad():p=torch.softmax(m(torch.tensor((extract(audio[key])-mu)/sd)[None]),-1)[0].numpy().astype(np.float64)
   p/=p.sum(1,keepdims=True);q,full=expected(r);f=ids(r['qs'][1-r['role']])
   absent=[a for a in sorted(alllex)if len(a)==len(q)and a!=f and not contains(full,a)];a=absent[0];assert not contains(full,f)
   qs=[q,f,a];w=released(len(p),len(q));rec=dict(arm=arm,key=str(key),root=r['root'],split=r['split'],condition=r['condition'],qual=r['qualified'],intent=r['intent'],q=q,foil=f,absent=a,frames=len(p),n_windows=len(w))
   g=tuple(x[0] for x in greedy(p));rec['greedy_edits']=edit(g,full);rec['full']=len(full);rec['greedy_word']=contains(g,q)
   rec['whole']=[mass(p[None],x)[0].tolist()for x in qs]
   if r['span'] is not None:
    lo=max(0,int(np.ceil((r['span'][0]+r['mark_offset']+640)/160))-1);hi=min(len(p),int(np.ceil((r['span'][1]+r['mark_offset']+640)/160))-1)
    rec['oracle']=[mass(p[None,lo:hi],x)[0].tolist()for x in qs]
    if len(w):
     z=np.stack([score_windows(p,x,w)for x in qs],1);num+=len(w)*3
     n=near_mask(w[:,0],w[:,1],lo,hi);rec['max']=z.max(0).tolist();rec['near_n']=int(n.sum())
     if n.any():
      rec['near']=z[n].max(0).tolist();rec['off']=z[~n].max(0).tolist()if (~n).any()else None
      # same released window: pick target max among near, compare others at the same window
      rec['same']=[z[np.flatnonzero(n)[z[n,0,i].argmax()],:,i].tolist()for i in (0,1)]
   rows.append(rec)
  print(arm,len(rows),num,time.monotonic()-t,flush=True)
  (P/'private-rows.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
 def stat(g):
  a=[r for r in g if 'oracle'in r];b=[r for r in a if 'near'in r];o=[r for r in b if r['off'] is not None]
  out=dict(n=len(g),oracle_n=len(a),near_n=len(b),off_n=len(o),greedy_words=sum(r['greedy_word']for r in g),edits=sum(r['greedy_edits']for r in g),phones=sum(r['full']for r in g))
  for i,s in enumerate(('exact','contains')):
   out[s]=dict(oracle_sibling=sum(r['oracle'][0][i]>r['oracle'][1][i]for r in a),oracle_joint=sum(r['oracle'][0][i]>max(r['oracle'][1][i],r['oracle'][2][i])for r in a),whole_sibling=sum(r['whole'][0][i]>r['whole'][1][i]for r in g),release_same=sum(r['same'][i][0]>max(r['same'][i][1:])for r in b),release_all=sum(r['near'][0][i]>max(r['max'][1][i],r['max'][2][i])for r in b),release_off=sum(r['near'][0][i]>r['off'][0][i]for r in o),release_joint=sum(r['near'][0][i]>max(r['off'][0][i],r['max'][1][i],r['max'][2][i])for r in o),median_oracle=float(np.median([r['oracle'][0][i]for r in a]))if a else None)
  return out
 groups={}
 for arm in ARMS:
  for root in ROOTS:
   for split in ('CAL','LOCKED'):
    for c in ('clean','white5'):
     g=[r for r in rows if (r['arm'],r['root'],r['split'],r['condition'])==(arm,root,split,c)]
     for qual in ('all','qualified','unqualified'):
      a=[r for r in g if qual=='all'or r['qual']==(qual=='qualified')]
      groups['|'.join((arm,root,split,c,qual))]=stat(a)
 # Pair reciprocity on same query against different audio (sibling role, same family/carrier/source/condition).
 # No new fit and no claim of continuous FA/h.
 (P/'aggregate.json').write_text(json.dumps(dict(scope='exposed V1373; identical causal logits; native body marks privileged; one lexically absent same-length query; fixed released windows; not event FAR',forwards=len(rows),release_query_cells=num,groups=groups,seconds=time.monotonic()-t),indent=2)+'\n')
if __name__=='__main__':main()
