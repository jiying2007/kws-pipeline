"""White-noise actual frozen W2V replay, historical/clean cached controls."""
import collections,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
from transformers import Wav2Vec2ForCTC,Wav2Vec2Processor
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context'
sys.path.insert(0,str(R/'v1321_sequence'));sys.path.insert(0,str(R/'v1324_factor_supplement'))
from audit import evaluate,aggregate
J=lambda p:json.loads(p.read_text());H=lambda a:hashlib.sha256(a.tobytes()).hexdigest();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 A=R/'v1319_lexical/assets/w2v'
 if J(A/'meta.json')['sha']!='22aad52d435eb6dbaf354bdad9b0da84ce7d6156' or sha(A/'model.safetensors')!='8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a':raise ValueError('asset drift')
 m,info=Wav2Vec2ForCTC.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager')
 if info['missing_keys']!=['wav2vec2.masked_spec_embed'] or any(info[k]for k in ('unexpected_keys','mismatched_keys')):raise ValueError('checkpoint contract')
 m.eval().requires_grad_(False);m.config.apply_spec_augment=False;m.wav2vec2.masked_spec_embed.zero_();proc=Wav2Vec2Processor.from_pretrained(str(A),local_files_only=True)
 d=J(P/'board.json');Z=np.load(P/'audio.npz');fr=J(C/'feature-receipt.json');F=np.load(C/'features.npz');old=J(C/'receipt.json')['results'];bd={r['key']:r for r in J(C/'board.json')['rows']}
 if sha(P/'audio.npz')!=d['archive_sha'] or sha(C/'features.npz')!=fr['archive_sha']:raise ValueError('archive drift')
 frec={r['key']:r for r in fr['rows']};cache={};crows={};roots=set();actual=0;start=time.monotonic()
 def hidden(x):
  nonlocal actual
  actual+=1;inp=proc(x.astype(np.float32)/32768,sampling_rate=16000,return_tensors='pt').input_values
  with torch.inference_mode():return m.wav2vec2(inp,output_hidden_states=True,return_dict=True).hidden_states[12][0].numpy().copy()
 for r in d['rows']:
  x=Z[r['key']]
  if H(x)!=r['pcm_sha']:raise ValueError('PCM drift')
  if r['condition']=='historical':
   k=r['original_historical'];a=F['new:'+k+'|w2v_hidden12'];b=F['new:'+r['original_clean']+'|w2v_hidden12']
   if H(a)!=frec[k]['feature_sha']['w2v_hidden12'] or H(b)!=frec[r['original_clean']]['feature_sha']['w2v_hidden12'] or H(x)!=bd[k]['pcm_sha']:raise ValueError('cached drift')
   if r['root']not in roots:
    y=hidden(x);roots.add(r['root'])
    if not np.array_equal(y,a):raise ValueError('historical feature parity')
   crows[r['original_clean']]=dict(r,condition='clean',pcm_sha=bd[r['original_clean']]['pcm_sha'],key=r['original_clean']);cache[r['original_clean']]=b
  else:a=hidden(x)
  if a.shape!=((len(x)-400)//320+1,768):raise ValueError('grid')
  cache[r['key']]=a
  if actual and actual%16==0 and r['condition']=='white':print('forward',actual,round(time.monotonic()-start,2),flush=True)
 np.savez(P/'white-features.npz',**{r['key']:cache[r['key']]for r in d['rows']if r['condition']=='white'})
 Crows=list(crows.values())+d['rows'];fam={r['family']:r for r in J(C/'design.json')['families']};out={};receipts={};posts={}
 for arm in ('w2v_hidden12-frozen','w2v_hidden12-full','w2v_hidden12-full_kd'):
  ckpath=C/(arm+'-model.pt')
  if sha(ckpath)!=old[arm]['model_sha']:raise ValueError('head drift')
  ck=torch.load(ckpath,weights_only=False);idx={v:i for i,v in enumerate(ck['vocab'])};path=lambda q:[idx[x.rstrip('012')]for x in q]
  queries={tuple(path(q))for f in fam.values()if f['split']=='held'for q in f['phones']}
  head=torch.nn.Linear(len(ck['mu']),len(ck['vocab']));head.load_state_dict(ck['state']);head.eval()
  oldrows={v['key']:v for s in ('full','held')for v in old[arm]['rows'][s]};rr=[]
  with torch.inference_mode():
   for r in Crows:
    k=r['key'];p=head(torch.from_numpy((cache[k]-ck['mu'])/ck['sd'])).log_softmax(-1).numpy()
    if r['condition']!='white':
     orig=r['original_historical']if r['condition']=='historical'else r['original_clean']
     if H(p)!=oldrows[orig]['post_sha']:raise ValueError('posterior parity')
    else:posts[arm+'|'+k]=p
    body=path(r['parts'][r['body_index']]);foil=path(fam[r['family']]['phones'][1-r['role']]);expected=path(r['phones']);parts=r['parts'];alt=path(sum(parts[:r['body_index']]+[fam[r['family']]['phones'][1-r['role']]]+parts[r['body_index']+1:],[]))
    e=evaluate(p,r,body,foil,queries,expected,alt)
    rr.append(dict(key=k,condition=r['condition'],split=r['split'],family=r['family'],root=r['root'],pair=r['pair'],role=r['role'],pcm_sha=r['pcm_sha'],feature_sha=H(cache[k]),post_sha=H(p),**e))
  g=collections.defaultdict(list)
  for r in rr:
   for group in (r['split'],r['split']+'|family'+str(r['family']),r['split']+'|'+r['root']):g[r['condition']+'|'+group].append(r)
  out[arm]={k:aggregate(v)for k,v in g.items()};receipts[arm]=rr
  print(arm,{k:v for k,v in out[arm].items()if k.endswith('|held')or k.endswith('|full')},flush=True)
 powder={}
 for cond in ('historical','white'):
  r=[r for r in d['rows']if r['condition']==cond]
  powder[cond]={scope:{'median_snr':float(np.median([v[scope]['snr']for v in r])),'median_band_snr':np.median([v[scope]['band_snr']for v in r],0).tolist(),'mean_noise_fraction':np.mean([v[scope]['noise_fraction']for v in r],0).tolist()}for scope in ('broad','body_metrics')}
 np.savez_compressed(P/'white-post.npz',**posts)
 (P/'receipt.json').write_text(json.dumps(receipts,indent=2)+'\n');(P/'aggregate.json').write_text(json.dumps(dict(base='9d3095dc86e6fa4dc892a42362c7d3162ecbf8c7',actual_w2v=actual,actual_heads=sum(map(len,receipts.values())),power=powder,results=out,scope='Exposed ordinary-word fixed same-seed remix, same exact old PCM, same gain/sample grid; no fit and no new lexical family. Full-support clips are absent-query controls, not independent continuous FAR. White not used in prior fit but now exposed.'),indent=2)+'\n')
if __name__=='__main__':main()
