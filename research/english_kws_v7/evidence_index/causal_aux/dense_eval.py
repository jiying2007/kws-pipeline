"""Separate already-exposed diagnostic; original frozen results remain immutable."""
import json,collections,time,hashlib
from pathlib import Path
import numpy as np,torch
from model import CausalAux
from eval import first_event
from summarize import calc
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(2);D=J(P/'manifest.json');F=J(P/'dense-fit-receipt.json');assert F['dense_protocol_sha']==sha(P/'dense_protocol.json')and sha(P/'features.npz')==D['archive_sha'];f=P/'dense_bg_qualified-model.pt';assert sha(f)==F['model_sha'];c=torch.load(f,weights_only=False);m=CausalAux();m.load_state_dict(c['state']);m.eval();Z=np.load(P/'features.npz');mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);rows=[];post={};G=collections.defaultdict(list)
 with torch.inference_mode():
  for r in D['rows']:
   x=Z[r['key']];assert H(x)==r['feature_sha'];p=m(torch.from_numpy(((x-mu)/sd)[None]),torch.tensor([r['query']],dtype=torch.float32))[0].numpy();post[r['key']]=p
   rr=dict(r,early=p[r['release'][0]-1].tolist(),late=p[r['release'][1]-1].tolist(),first_event=first_event(p[:,0]),post_sha=H(p));t=rr['first_event'];a,b=r['body_interval'];rr['event']='reject'if t is None and r['role']==0 else'miss'if t is None else'false'if r['role']==0 else'hit'if a<=t<=b+8000 else'wrong_time';rows.append(rr)
   for k in ('all',r['condition'],r['condition']+'|onset'+str(r['onset']),r['condition']+'|onset'+str(r['onset'])+'|'+('repeat_consonant'if r['family']<4 else'syllabic_overlap'),r['root'],'family'+str(r['family'])):G[r['split'],k].append(rr)
 z=P/'dense_bg_qualified-post.npz';np.savez_compressed(z,**post);(P/'dense-eval-receipt.json').write_text(json.dumps(dict(rows=rows,post_sha=sha(z),fit_sha=sha(P/'dense-fit-receipt.json'),actual=len(rows)),indent=2)+'\n');res={'|'.join(k):calc(v)for k,v in G.items()}
 (P/'dense-aggregate.json').write_text(json.dumps(dict(scope='Post-exposure dense background repair; no fresh validation, same held board already observed.',fit=F,metrics=res),indent=2)+'\n')
 print('CHECK',res['CHECK|all'],flush=True)
if __name__=='__main__':main()
