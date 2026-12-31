"""Measure final factor objective on exact old TRAIN clean/noisy pairs, not minibatch loss."""
import json,hashlib,collections,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context'
sys.path.insert(0,str(R/'v1324_factor_supplement'));from audit import factors
sys.path.insert(0,str(R/'v1324_sequence_bins'));from sequence_mass_bins import partition
J=lambda p:json.load(open(p));H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 import torch
 vocab=torch.load(C/'w2v_hidden12-full-model.pt',weights_only=False)['vocab'];idx={v:i for i,v in enumerate(vocab)};path=lambda p:[idx[x.rstrip('012')]for x in p]
 old=J(C/'receipt.json')['results'];curr=J(P/'receipt.json')['results'];base=np.load(C/'w2v_hidden12-frozen-post.npz');full=np.load(C/'w2v_hidden12-full-post.npz');rmap={}
 for s,folder in [('base',R/'v1320_grounded'),('onset',C),('full',C)]:
  g=collections.defaultdict(dict);fam={r['family']:r for r in J(folder/'design.json')['families']}
  for r in J(folder/'board.json')['rows']:
   if r['arm']=='original' and (s=='base' or r['split']==s):g[r['pair'],r['role']][r['condition']]=r
  name='w2v_hidden12-frozen'if s=='base'else'w2v_hidden12-full';t=base if s=='base'else full;rec={r['key']:r for r in old[name]['rows'][s]}
  for pair,v in g.items():
   c=v['clean'];n=v['5dB'];p=t[s+':'+c['key']];assert H(p)==rec[c['key']]['post_sha'];parts=c['parts'];i=c['body_index'];ref=path(c['phones']);foil=path(sum(parts[:i]+[fam[c['family']]['phones'][1-c['role']]]+parts[i+1:],[]));b=partition(p,ref,foil);a=rec[c['key']];ok=a['unique']and not a['foil']and b['ref']>=.1 and b['conditional']>=.9
   for cond,key in [('5dB',n['key']),('white','train:'+s+':'+c['key'])]:rmap[s,key]=(cond,ok,p)
 out={}
 for a,m in curr.items():
  z=np.load(P/(a+'-post.npz'));look={(s,r['key']):r for s in ('base','onset','full')for r in m['rows'][s]};g=collections.defaultdict(lambda:[[],[]])
  for (s,key),(cond,eligible,t)in rmap.items():
   p=z[s+':'+key];assert H(p)==look[s,key]['post_sha'] and p.shape==t.shape
   k,q,_=factors(t,p)
   for qk in [s+'|'+cond+'|all']+([s+'|'+cond+'|qualified']if eligible else []):g[qk][0].extend(k);g[qk][1].extend(q)
  out[a]={k:dict(frames=len(v[0]),mass=float(np.mean(v[0])),identity=float(np.mean(v[1])),total=float(np.mean(np.array(v[0])+v[1])))for k,v in g.items()}
 (P/'factor-audit-aggregate.json').write_text(json.dumps(dict(scope='All TRAIN paired final posterior checks; no fresh held or timing evidence. Whole distribution forward KL exact decomposition.',readouts=len(curr)*len(rmap),arms=out),indent=2)+'\n')
 for a,m in out.items():print(a,{k:(round(v['mass'],4),round(v['identity'],4))for k,v in m.items()if k.endswith('qualified')})
if __name__=='__main__':main()
