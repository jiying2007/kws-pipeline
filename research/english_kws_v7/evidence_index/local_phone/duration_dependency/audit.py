"""Real frozen TRAIN and exposed development endpoint audit, no fit."""
from pathlib import Path
import sys,json,collections,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1362_sequence'
sys.path.insert(0,str(R/'v1360_adaptive'))
from mine_all import base_model,J,sha,H,ids
from train_data import extract
sys.path.insert(0,str(V))
from bottleneck import Evidence,numpy_path,MAX_D
from alignment_diagnostic import path
sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
sys.path.insert(0,str(P))
from feasible import score,feasible,EPS
CUT=(-1.,0.,.5,1.,1.5,2.)
def classify(q,t,intents,seen):
 i=[j for j,(a,s,b)in enumerate(intents)if a==q and b<=t<=b+8000]
 if i:
  kind='duplicate'if i[0]in seen else 'matched';seen.add(i[0]);return kind
 if any(a==q and s<=t<b for a,s,b in intents):return 'early'
 if any(a^1==q and s<=t<=b+8000 for a,s,b in intents):return 'sibling'
 return 'other'
def diagnose(e,q,end,old):
 # Segment path cannot start more than MAX_D*U frames back.
 z=e[max(0,end-MAX_D*len(q)):end]
 ref=score(z,q);assert abs(ref-old)<1e-8
 all3=score(z,q,[3]*len(q));assert all3<=ref+1e-8
 per=[score(z,q,[3 if k==j else 2 for k in range(len(q))])for j in range(len(q))]
 assert all(v<=ref+1e-8 for v in per)
 opt=feasible(z,q,ref-EPS);assert opt['paths']>0
 assert set(opt['forced_short'])=={j for j,v in enumerate(per)if v<ref-EPS}
 _,_,ds,part=path(e,q,end)
 return dict(score=ref,all3=all3,per3=per,chosen_durations=ds,chosen_argmin=int(np.argmin(part)),optimal_feasible=opt,window_frames=len(z))
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);base,mu,sd,b=base_model();arm=sys.argv[1];f=J(V/(arm+'-fit.json'));fp=V/(arm+'-model.pt');assert sha(fp)==f['sha'];m=Evidence(base);m.load_state_dict(torch.load(fp,weights_only=True));m.eval()
 rr0=J(V/(arm+'-receipt.json'));zz0=np.load(V/(arm+'-trace.npz'));records=[];events=[];forward=0;cells=0;maxpar=0.;seconds=collections.Counter();streams=0
 for split in ('train','check'):
  d=J(V/split/'check-manifest.json');af=V/split/'check-audio.npz';assert sha(af)==d['audio_sha'];Z=np.load(af);rows=d['rows'];qs={r['family']:[ids(q)for q in r['qs']]for r in rows};keys=[2*i+j for i in sorted(qs)for j in (0,1)if any(r['family']==i and r['intent']for r in rows)];Q=[list(qs[k//2][k%2])for k in keys]
  qual=collections.defaultdict(dict)
  for r in rows:
   if r['condition']=='clean':qual[r['pair']][r['role']]=r['qualified']
  admitted={p for p,y in qual.items()if len(y)==2 and all(y.values())}
  for root in ('piper','kitten'):
   for voice in (0,1):
    for carrier in (0,1):
     for co in ('clean','white5'):
      rr=[r for r in rows if (r['root'],r['voice'],r['carrier'],r['condition'])==(root,voice,carrier,co)and (split=='check'or r['pair']in admitted)]
      if not rr:continue
      rng=np.random.default_rng(136200);rr=[rr[i]for i in rng.permutation(len(rr))];parts=[];ints=[];off=0
      for r in rr:
       y=Z[r['pcm_key']];assert H(y)==r['pcm_sha']
       if r['intent']:
        a,bb=r['span'];ints.append((2*r['family']+r['role'],int(round(a+r['mark_offset']+off)),int(round(bb+r['mark_offset']+off))))
       parts.extend([y,np.zeros(3200,np.int16)]);off+=len(y)+3200
      pcm=np.concatenate(parts);k=f'{root}|{voice}|{carrier}|{co}'
      with torch.no_grad():_,e=m(torch.tensor((extract(pcm)-mu)/sd)[None]);e=e[0].numpy().astype(float)
      forward+=1;seconds[split]+=len(pcm)/16000;streams+=1
      ends=np.arange(8,len(e)+1,4);a0=np.stack([numpy_path(e,q)for q in Q],1)[ends-1];a3=np.stack([score(e,q,[3]*len(q),True)for q in Q],1)[ends-1];cells+=a0.size
      assert (a3<=a0+1e-8).all()
      if split=='check':
       v=rr0['streams'][k];assert H(pcm)==v['pcm_sha'] and v['intents']==[list(x)for x in ints] and v['keys']==keys
       diff=float(abs(zz0[k+'|seq']-a0).max());maxpar=max(maxpar,diff);assert diff<1e-8
      cache={}
      for cut in CUT:
       before=callbacks(a0,ends,keys,cut);after=callbacks(a3,ends,keys,cut);m0=match(before,ints);m3=match(after,ints)
       if split=='check':assert dict(m0)==v['events'][str(cut)]
       events.append(dict(split=split,stream=k,cut=cut,old=m0,min3=m3))
       seen=set()
       for q,t in before:
        i=int(np.searchsorted(ends,t//160));j=keys.index(q);old=float(a0[i,j]);new=float(a3[i,j]);assert ends[i]==t//160
        key=(q,t)
        if key not in cache:cache[key]=diagnose(e,Q[j],t//160,old)
        z=cache[key];assert abs(z['all3']-new)<1e-8
        win3=int(a3[i].argmax());v3=a3[i,win3]>=cut
        # Every slot's ability to extend to three frames at same event cut.
        ext=feasible(e[max(0,t//160-MAX_D*len(Q[j])):t//160],Q[j],cut)
        force={n for n,vv in enumerate(z['per3'])if vv<cut};assert set(ext['forced_short'])==force
        assert ext['paths']>0
        records.append(dict(split=split,stream=k,cut=cut,query=q,t=t,kind=classify(q,t,ints,seen),same_score=bool(abs(new-old)<=EPS),still_pass=bool(new>=cut),same_winner=bool(v3 and win3==j),forced_at_cut=sorted(force),any_joint_conflict=bool(new<cut and not force),feasible_at_cut=ext,**z))
      print(arm,split,k,'events',len(cache),flush=True)
 (P/(arm+'-receipt.json')).write_text(json.dumps(dict(model_sha=f['sha'],scope='TRAIN admitted crossed pairs and exposed V1362 dev only, all original fixed cuts; no threshold or duration selected',forward=forward,seconds=seconds,streams=streams,score_cells=cells,check_parity=maxpar,records=records,events=events),separators=(',',':'))+'\n')
 print('done',arm,forward,len(records),seconds,cells,flush=True)
if __name__=='__main__':main()
