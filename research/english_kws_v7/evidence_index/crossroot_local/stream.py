"""Actual continuous causal replay of a deterministic concatenation of held carrier sentences.
Synthetic padded utterances are not natural non-intent exposure or FAR qualification."""
import sys,json,collections
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;sys.path.extend([str(P.parent/'v1338_ordered_evidence'),str(P.parent/'v1337_joint_word')])
from ordered import ordered,position_odds
from features import extract
from local_model import Local,PHONES
from eval import strongest
from train import sha,H
def match_events(events,intents):
 # Nonoverlapping intent time windows; each callback and intent matched at most once.
 for a,b in zip(intents,intents[1:]):
  if a[2]+8000>=b[2]:raise ValueError('ambiguous intent windows')
 matched=set();counts=collections.Counter()
 for qi,t in events:
  legal=[i for i,(k,s,e)in enumerate(intents)if k==qi and e<=t<=e+8000]
  if legal:
   i=legal[0]
   if i in matched:counts['duplicate']+=1
   else:matched.add(i)
  elif any(k==qi and s<=t<e for k,s,e in intents):counts['early']+=1
  elif any(k^1==qi and s<=t<=e+8000 for k,s,e in intents):counts['sibling']+=1
  else:counts['other_false']+=1
 counts['matched']=len(matched);counts['intents']=len(intents);counts['callbacks']=len(events);return dict(counts)
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=json.loads((P/'manifest.json').read_text());fit=json.loads((P/'fit.json').read_text());archive=P/'check-audio.npz';assert sha(archive)==d['check_audio_sha'];Z=np.load(archive);Q=[]
 for a,b,p,suffix,*_ in d['families']:Q.extend([[PHONES.index(p.rstrip('012'))for p in x.split()]for x in (p,p+' '+suffix)])
 out={};receipts=[]
 for arm in ('mixed','mixed_cross'):
  t=fit['arms'][arm];m=Local().eval();fp=P/(arm+'-model.pt');assert sha(fp)==t['sha'];m.load_state_dict(torch.load(fp,weights_only=True));mu=np.array(t['mean'],np.float32);sd=np.array(t['std'],np.float32);out[arm]={}
  for root in ('piper','kitten'):
   for cond in ('clean','white5'):
    rows=[r for r in d['rows']if r['split']=='CHECK'and r['root']==root and r['condition']==cond];rng=np.random.default_rng(134001);rows=[rows[i]for i in rng.permutation(len(rows))];parts=[];intents=[];off=0
    for r in rows:
     x=Z[r['key']];assert H(x)==r['pcm_sha'];parts.extend([x,np.zeros(1600,np.int16)]);s,e=r['body_span'];intents.append((2*r['family']+r['role'],s+off,e+off));off+=len(x)+1600
    pcm=np.concatenate(parts);x=extract(pcm);N=len(x)
    with torch.no_grad():z=m(torch.tensor((x-mu)/sd)[None])[0].softmax(-1).numpy()
    lp=np.log(np.maximum(z,1e-30));A=[position_odds(lp,q)for q in Q];B=[strongest(lp,q)for q in Q];events=[[],[]];active=np.zeros((2,12),bool)
    for end in range(8,N+1,4):
     start=max(0,end-48);v=[]
     for i,q in enumerate(Q):
      if end-start<len(q):v.append([False,False]);continue
      a,w,_=ordered(A[i][:,start:end]);b,y,_=ordered(B[i][:,start:end]);v.append([a>0 and w>0,b>0 and y>0])
     now=np.array(v).T
     for k in range(2):
      for qi in np.flatnonzero(now[k]&~active[k]):events[k].append([int(qi),end*160])
     active=now
    key=root+'|'+cond;out[arm][key]=dict(seconds=len(pcm)/16000,weak_abs=match_events(events[0],intents),weak_relative=match_events(events[1],intents));receipts.append(dict(arm=arm,group=key,pcm_sha=H(pcm),intents=intents,events=events,rows=[r['key']for r in rows]));print(arm,key,out[arm][key],flush=True)
 (P/'stream-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');(P/'stream-receipt.json').write_text(json.dumps(receipts,separators=(',',':'))+'\n')
if __name__=='__main__':main()
