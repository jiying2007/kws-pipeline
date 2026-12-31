"""Equal-budget broad vs shared vocabulary, expanding only output head."""
import collections,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1322_readout';C=R/'v1324_context';F=R/'v1325_factor_kd'
sys.path.insert(0,str(R/'v1325_vocab_migration'));sys.path.insert(0,str(R/'v1321_sequence'))
from vocab_migration import expand,encode
from student import collapse,sequence_matches
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def alignment_detail(pred,ref,old_n):
    # deterministic edit alignment; tie order match/substitution, deletion, insertion.
    m,n=len(ref),len(pred);d=np.zeros((m+1,n+1),dtype=np.int32);back=np.zeros((m+1,n+1),dtype=np.int8);d[:,0]=np.arange(m+1);d[0,:]=np.arange(n+1);back[1:,0]=1;back[0,1:]=2
    for i in range(1,m+1):
        for j in range(1,n+1):
            v=(int(d[i-1,j-1])+(ref[i-1]!=pred[j-1]),int(d[i-1,j])+1,int(d[i,j-1])+1);k=min(range(3),key=v.__getitem__);d[i,j]=v[k];back[i,j]=k
    i,j=m,n;new_correct=0;correct=collections.Counter()
    while i or j:
        k=back[i,j]
        if k==0:
            if ref[i-1]>=old_n and ref[i-1]==pred[j-1]:new_correct+=1;correct[ref[i-1]]+=1
            i-=1;j-=1
        elif k==1:i-=1
        else:j-=1
    return int(d[m,n]),new_correct,dict(correct)
def alignment(pred,ref,old_n):return alignment_detail(pred,ref,old_n)[:2]
class ResidualHead(nn.Module):
 def __init__(self,linear):
  super().__init__();self.linear=linear;self.down=nn.Linear(linear.in_features,64);self.up=nn.Linear(64,linear.out_features)
  with torch.no_grad():self.up.weight.zero_();self.up.bias.zero_()
 def forward(self,x):return self.linear(x)+self.up(nn.functional.gelu(self.down(x)))
def create_head(c,vocab):
    old=c['vocab'];m=nn.Linear(len(c['mu']),len(vocab))
    if list(vocab)==list(old):m.load_state_dict(c['state'])
    else:
        if tuple(vocab)!=expand(old):raise ValueError('invalid migration map')
        with torch.no_grad():
            m.weight.zero_();m.bias.fill_(-2.);m.weight[:len(old)].copy_(c['state']['weight']);m.bias[:len(old)].copy_(c['state']['bias'])
    return m
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);proto=J(P/'protocol.json');oldrec=J(F/'receipt.json')['results']['prior_full'];init=F/'prior_full-model.pt';assert sha(init)==oldrec['model_sha'];c=torch.load(init,weights_only=False);old=c['vocab'];new=expand(old);mu,sd=c['mu'],c['sd'];nold=len(old)
 cache={};maps={}
 for cid,folder in [('old',V),('ctx',C),('prev',F),('new',P)]:
  f=J(folder/'feature-receipt.json');assert sha(folder/'features.npz')==f['archive_sha'];cache[cid]=np.load(folder/'features.npz');maps[cid]={(r['split'],r['key']):r for r in f['rows']}
 sets=collections.defaultdict(list);features={}
 def add(folder,rr,s,cid,csp):
  fam={q['family']:q for q in J(folder/'design.json')['families']}
  for rr0 in rr:
   r=dict(rr0);i=r['body_index'];r['dataset']=s;r['y']=encode(r['phones'],new);r['body_ids']=encode(r['parts'][i],new);r['foil_ids']=encode(fam[r['family']]['phones'][1-r['role']],new)
   z=maps[cid][csp,r['key']];a=cache[cid][csp+':'+r['key']+'|w2v_hidden12']
   if H(a)!=z['feature_sha']['w2v_hidden12'] or z['pcm_sha']!=r['pcm_sha'] or len(a)!=z['frames']:raise ValueError('cache integrity')
   features[s,r['key']]=torch.from_numpy((a-mu)/sd);sets[s].append(r)
 for folder,s,cid,csp,flt in [(R/'v1320_grounded','base','old','train',None),(R/'v1321_transfer_pilot','transfer','old','transfer',None),(C,'old_held','ctx','new','held'),(F,'prior_held','prev','new','held')]:
  rr=[r for r in J(folder/'board.json')['rows']if r['arm']=='original'and(flt is None or r['split']==flt)];add(folder,rr,s,cid,csp)
 B=J(P/'board.json')['rows']
 for s in ('broad','shared','held_broad','held_shared','held_broad_extension','held_shared_extension'):add(P,[r for r in B if r['split']==s],s,'new','new')
 assert {k:len(v)for k,v in sets.items()}==dict(base=192,transfer=96,old_held=64,prior_held=96,broad=144,shared=144,held_broad=96,held_shared=96,held_broad_extension=24,held_shared_extension=24)
 held_queries=sorted({tuple(r['body_ids'])for s in sets if s.startswith('held_')for r in sets[s]})
 train=('base','broad','shared')
 for s in train:
  for r in sets[s]:assert not any(tuple(r['y'][i:i+len(q)])==q for q in held_queries for i in range(len(r['y'])-len(q)+1))
 def groups(s,cond):
  g=collections.defaultdict(dict)
  for r in sets[s]:
   key=(r['role'],r['condition']);assert key not in g[r['pair']];g[r['pair']][key]=r
  assert all(set(v)=={(i,q)for i in (0,1)for q in ('clean',cond)}for v in g.values())
  return [g[k]for k in sorted(g)]
 G=dict(base=groups('base','5dB'),broad=groups('broad','white'),shared=groups('shared','white'));assert tuple(len(G[s])for s in ('base','broad','shared'))==(48,36,36)
 # Match the pair ordering source and carrier across the two added curricula.
 def pairkey(g):r=g[0,'clean'];return (r['family']%9,r['source'],r['carrier'])
 for s in ('broad','shared'):G[s]=sorted(G[s],key=pairkey)
 assert [pairkey(g)for g in G['broad']]==[pairkey(g)for g in G['shared']]
 rng=np.random.default_rng(proto['seed']);schedule=[(rng.choice(48,2,replace=False).tolist(),rng.choice(36,2,replace=False).tolist())for _ in range(proto['steps'])]
 (P/'schedule.json').write_text(json.dumps(schedule)+'\n');results={}
 for name in ('prior26','masked40',*proto['arms']):
  vocab=old if name in ('prior26','legacy_shared')else new;m=create_head(c,vocab);torch.manual_seed(proto['seed']);m=ResidualHead(m)if name=='expanded_broad_residual'else m;opt=torch.optim.AdamW(m.parameters(),lr=proto['lr'],weight_decay=.01);losses=[];counts=collections.Counter();label_counts=collections.Counter();seen=set();t0=time.monotonic()
  if name in proto['arms']:
   for bi,ni in schedule:
    a=[G['base'][i]for i in bi]
    types=['broad','shared']if name=='expanded_mixed'else ['broad','broad']if name in ('expanded_broad','expanded_broad_residual')else ['shared','shared']
    a.extend(G[s][j]for s,j in zip(types,ni))
    rr=[g[k]for g in a for k in sorted(g)];counts.update(r['dataset']for r in rr);seen.update((r['dataset'],r['key'])for r in rr);label_counts.update(new[q]for r in rr for q in r['y'])
    f=[features[r['dataset'],r['key']]for r in rr];il=torch.tensor([len(t)for t in f]);tl=torch.tensor([len(r['y'])for r in rr]);batch=torch.zeros(len(f),max(il).item(),len(mu))
    for j,x in enumerate(f):batch[j,:len(x)]=x
    y=torch.tensor(sum([r['y']for r in rr],[]));assert int(y.max())<len(vocab);l=m(batch).log_softmax(-1).transpose(0,1)
    loss=(nn.functional.ctc_loss(l,y,il,tl,blank=0,reduction='none',zero_infinity=False)/tl).mean()
    if not torch.isfinite(loss):raise ValueError('nonfinite fit')
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
   print(name,'updates',len(losses),'seconds',time.monotonic()-t0,'loss',np.mean(losses[-32:]),flush=True)
  m.eval();model=P/(name+'-model.pt');torch.save(dict(state=m.state_dict(),vocab=list(vocab),mu=mu,sd=sd,name=name,mask_old=name=='masked40'),model);out={};post={}
  with torch.inference_mode():
   for s,rr in sets.items():
    vals=[]
    for r in rr:
     x=features[s,r['key']];logits=m(x)
     if name=='masked40':logits=logits[:,:nold]
     p=logits.log_softmax(-1).numpy();pp=collapse(p.argmax(1));pred=[q[0]for q in pp];own=sequence_matches(pp,r['body_ids']);foil=sequence_matches(pp,r['foil_ids']);absent=[q for q in held_queries if not any(tuple(r['y'][i:i+len(q)])==q for i in range(len(r['y'])-len(q)+1))];foreign=sum(len(sequence_matches(pp,list(q)))for q in absent);ed,ncorrect,byid=alignment_detail(pred,r['y'],nold)
     vals.append(dict(key=r['key'],pair=r['pair'],role=r['role'],root=r['root'],family=r['family'],condition=r['condition'],unique=len(own)==1 and not foil,foil=len(foil),foreign=foreign,exact=pred==r['y'],edits=ed,ref_len=len(r['y']),new_ref=sum(q>=nold for q in r['y']),new_correct=ncorrect,new_ref_by_phone=dict(collections.Counter(new[q]for q in r['y']if q>=nold)),new_correct_by_phone={new[q]:v for q,v in byid.items()},new_emit=sum(q>=nold for q in pred),representable=all(q<len(p[0])for q in r['body_ids']),post_sha=H(p)))
     post[s+':'+r['key']]=p
    out[s]=vals
  np.savez_compressed(P/(name+'-post.npz'),**post);results[name]=dict(params=sum(p.numel()for p in m.parameters()),outputs=len(vocab),effective_outputs=nold if name=='masked40'else len(vocab),updates=len(losses),train_instances=dict(counts),distinct_train_rows=len(seen),train_phone_counts=dict(sorted(label_counts.items())),initial_sha=sha(init),model_sha=sha(model),loss_last=None if not losses else float(np.mean(losses[-32:])),rows=out)
  (P/'receipt.json').write_text(json.dumps(dict(results=results),indent=2)+'\n');print(name,'readouts',sum(map(len,out.values())),flush=True)
if __name__=='__main__':main()
