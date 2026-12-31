"""Matched frozen acoustic readout, no fitting on CHECK or TRANSFER, greedy open-set word and foil."""
import json,hashlib,collections,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent;R=P.parent
sys.path.append(str(R/'v1321_sequence'))
from student import collapse,sequence_matches
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def edit(a,b):
 d=list(range(len(b)+1))
 for x in a:
  e=[d[0]+1]
  for j,y in enumerate(b):e.append(min(d[j+1]+1,e[-1]+1,d[j]+(x!=y)))
  d=e
 return d[-1]
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 base=J(P/'feature-receipt.json');Z=np.load(P/'features.npz');assert sha(P/'features.npz')==base['archive_sha']
 rows={};frames={(r['split'],r['key']):r for r in base['rows']};design={}
 for split,dir in [('train','v1320_grounded'),('check','v1321_sequence'),('transfer','v1321_transfer_pilot')]:
  rows[split]=[r for r in J(R/dir/'board.json')['rows']if r['arm']=='original'];design[split]={f['family']:f for f in J(R/dir/'design.json')['families']}
 vocab=J(R/'v1321_sequence/blank-prior-receipt.json')['vocab'];idx={v:i for i,v in enumerate(vocab)}
 phone=lambda p:p.rstrip('012')
 def path(p):return [idx[phone(x)]for x in p]
 for split,rr in rows.items():
  for r in rr:
   r['y']=path(r['phones']);r['body_ids']=path(r['parts'][r['body_index']]);r['foil_ids']=path(design[split][r['family']]['phones'][1-r['role']])
   p=r['parts'];r['alt']=path(sum(p[:r['body_index']]+[design[split][r['family']]['phones'][1-r['role']]]+p[r['body_index']+1:],[]))
   assert len(r['y'])==len(r['alt']) and sum(a!=b for a,b in zip(r['y'],r['alt']))==1
   assert frames[split,r['key']]['pcm_sha']==r['pcm_sha']
   assert frames[split,r['key']]['frames']>=len(r['y'])+sum(a==b for a,b in zip(r['y'],r['y'][1:]))
 groups=collections.defaultdict(list)
 for r in rows['train']:groups[r['pair'],r['condition']].append(r)
 pairlist=list(groups.values());assert all(len(g)==2 and {r['role']for r in g}=={0,1}for g in pairlist)
 results={}
 for arm in ('mel40','w2v_hidden0','w2v_hidden6','w2v_hidden12'):
  F={}
  for split,rr in rows.items():
   for r in rr:
    k=r['key'];x=Z[split+':'+k+'|'+arm];assert H(x)==frames[split,k]['feature_sha'][arm];F[split,k]=x
  tr=np.concatenate([F['train',r['key']]for r in rows['train']]);mu=tr.mean(0);sd=tr.std(0).clip(.1,None);del tr
  for k,a in F.items():F[k]=(a-mu)/sd
  n=len(mu);torch.manual_seed(1322);m=nn.Linear(n,len(vocab))
  # zero initial logits except same blank prior, same output logits for all arms.
  with torch.no_grad():m.weight.zero_();m.bias.zero_();m.bias[0]=2.5
  opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);rng=np.random.default_rng(1321);losses=[]
  for step in range(512):
   rr=sum([pairlist[i]for i in rng.choice(len(pairlist),4,replace=False)],[]);f=[F['train',r['key']]for r in rr];il=torch.tensor([len(x)for x in f]);tl=torch.tensor([len(r['y'])for r in rr])
   batch=torch.zeros(len(f),max(il).item(),n)
   for j,x in enumerate(f):batch[j,:len(x)]=torch.from_numpy(x)
   y=torch.tensor(sum([r['y']for r in rr],[]));l=m(batch).log_softmax(-1).transpose(0,1)
   losses_i=nn.functional.ctc_loss(l,y,il,tl,blank=0,reduction='none',zero_infinity=False);loss=(losses_i/tl).mean()
   assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
  print(arm,'fit',np.mean(losses[-32:]),flush=True)
  model=P/(arm+'-model.pt');torch.save(dict(state=m.state_dict(),mu=mu,sd=sd,vocab=vocab,arm=arm),model)
  result=dict(params=sum(p.numel()for p in m.parameters()),model_sha=sha(model),updates=512,loss_last=float(np.mean(losses[-32:])),rows={})
  post={}
  with torch.inference_mode():
   for split,rr in rows.items():
    values=[]
    for r in rr:
     a=F[split,r['key']];l=m(torch.from_numpy(a)).log_softmax(-1);pr=l.numpy();pp=collapse(pr.argmax(1));v=[a for a,b in pp];body=sequence_matches(pp,r['body_ids']);foil=sequence_matches(pp,r['foil_ids'])
     a0,a1=[float(nn.functional.ctc_loss(l[:,None],torch.tensor(q),torch.tensor([len(l)]),torch.tensor([len(q)]),blank=0,reduction='sum'))for q in (r['y'],r['alt'])]
     # Do not turn offline nominal grid positions into physical callback times.
     values.append(dict(key=r['key'],root=r['root'],condition=r['condition'],family=r['family'],pair=r['pair'],role=r['role'],voice_new=r.get('voice_new'),carrier_new=r.get('carrier_new'),unique=len(body)==1 and not foil,body=len(body),foil=len(foil),exact=v==r['y'],edits=edit(v,r['y']),ref=len(r['y']),relative=a0<a1,margin=a1-a0,body_grid=[int(400+320*i-r['body_interval'][1])for i in body],post_sha=H(pr)))
     post[split+':'+r['key']]=pr
    result['rows'][split]=values;print(arm,split,'unique',sum(r['unique']for r in values),'/',len(values),flush=True)
  np.savez_compressed(P/(arm+'-post.npz'),**post);results[arm]=result
  (P/'readout-receipt.json').write_text(json.dumps(dict(results=results,scope='Exposed offline readout; only fit linear head on synthetic TRAIN, no target audio, all CHECK rows retained; no streaming or performance claim.'),indent=2)+'\n')
if __name__=='__main__':main()
