"""Frozen independent phone CTC extension discriminator on TDT-selected windows."""
import json,sys,hashlib,time,math,collections
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;PRE=R/'v1277_joint';sys.path.insert(0,str(PRE));from timit_contract import variants
from gate import J,sha,located,GRID
from scipy.special import logsumexp
H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def ctc(logp,seq,blank=53):
    seq=tuple(seq);p=np.asarray(logp,np.float64)
    if not len(p):return -np.inf
    z=np.full(2*len(seq)+1,blank,dtype=int);z[1::2]=seq;v=np.full(len(z),-np.inf);v[0]=0
    skip=(z!=blank);skip[:2]=False;skip[2:] &= z[2:]!=z[:-2]
    for row in p:
        one=np.r_[-np.inf,v[:-1]];two=np.full_like(v,-np.inf)
        if len(v)>2:two[2:]=np.where(skip[2:],v[:-2],-np.inf)
        v=np.logaddexp(np.logaddexp(v,one),two)+row[z]
    return float(logsumexp(v[-2:] if seq else v))
def event(r,t,m):
 if t is None or r['phone_margin']is None or r['score']<t or r['phone_margin']<m:return 'miss'if r['kind']=='pos'else'reject_'+r['kind']
 if r['kind']!='pos':return 'false_'+r['kind']
 if r['winner']!=r['query']:return 'wrong'
 return 'hit'if located(r['window'],r['body_interval'])else'mislocated'
def counts(rr,t,m):
 c=collections.Counter(event(r,t,m)for r in rr);n=collections.Counter(r['kind']for r in rr);return dict(n_pos=n['pos'],n_suffix=n['suffix'],n_unrelated=n['unrelated'],**{k:c[k]for k in ('hit','wrong','mislocated','miss','false_suffix','false_unrelated','reject_suffix','reject_unrelated')})
def run(split):
 if split=='CHECK':
  f=J(P/'phone-frozen.json');assert f['observer_protocol_sha']==sha(P/'observer-protocol.json')and f['cal_receipt_sha']==sha(P/'CAL-phone-receipt.json')
 D=J(P/(split+'-receipt.json'));B=J(P/(split+'-board.json'));ff=P/(split+'-audio.npz');assert sha(ff)==B['archive_sha']and D['board_sha']==sha(P/(split+'-board.json'));A=np.load(ff);des=J(P/'design.json');phones={r['body']:r['parts'][r['body_index']]for r in des['rows'] if r['split']==split};ext={q:w for f in des['families']if f['split']==split for q,w in f['extensions'].items()}
 from transformers import Wav2Vec2ForCTC
 path=PRE/'timit/model.safetensors';assert sha(path)=='1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8'
 torch.set_num_threads(3);torch.set_num_interop_threads(1);G,info=Wav2Vec2ForCTC.from_pretrained(str(PRE/'timit'),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager');assert not any(info[k]for k in ('missing_keys','unexpected_keys','mismatched_keys'));G.eval().requires_grad_(False)
 voc=J(PRE/'timit/vocab.json');assert voc['[PAD]']==53
 paths={w:variants(phones[w],voc)[0]for w in list(ext)+list(ext.values())};assert all(set(paths[q]).isdisjoint(paths[v])for q,v in ext.items())
 rows=[];cache={};npaths=0;st=time.monotonic()
 with torch.inference_mode():
  for r in D['rows']:
   key=r['key'];pcm=A[key];assert H(pcm)==r['pcm_sha'];x=pcm.astype(np.float32)/32768.;x=(x-x.mean())/np.sqrt(x.var()+1e-7);z=G(torch.tensor(x[None])).logits[0].log_softmax(-1).numpy();cache[key]=z
   q,v=min(r['top']['compact'].items(),key=lambda t:(-t[1]['score'],t[0]));a,b=v['window'];centers=200+320*np.arange(len(z));idx=np.where((centers>=a*1280)&(centers<(b+2)*1280))[0];bm=em=None
   if b+2<=r['encoded_frames'] and len(idx):
    y=z[idx];u=[ctc(y,p)for p in paths[q]];w=[ctc(y,p)for p in paths[ext[q]]];npaths+=len(u)+len(w);bm=float(logsumexp(u));em=float(logsumexp(w))
   # Infeasible path or exact topology is not evidence of absence. No infinite/forced success.
   pm=bm-em if bm is not None and np.isfinite(bm) and np.isfinite(em)else None
   rows.append(dict(key=key,kind=r['kind'],query=r['query'],root=r['root'],family=r['family'],condition=r['condition'],body_interval=r['body_interval'],winner=q,window=v['window'],score=v['score'],phone_margin=pm,base_mass=bm if bm is not None and np.isfinite(bm)else None,suffix_mass=em if em is not None and np.isfinite(em)else None,phone_frames=len(idx),posterior_sha=H(z),pcm_sha=H(pcm)))
   if len(rows)%10==0:print(split,len(rows),npaths,round(time.monotonic()-st,1),flush=True)
 f=P/(split+'-phone-post.npz');np.savez_compressed(f,**cache);(P/(split+'-phone-receipt.json')).write_text(json.dumps(dict(split=split,observer_protocol_sha=sha(P/'observer-protocol.json'),tdt_receipt_sha=sha(P/(split+'-receipt.json')),model_sha=sha(path),archive_sha=sha(f),actual=len(rows),ctc_paths=npaths,rows=rows),indent=2,allow_nan=False)+'\n')
 print(split,'phone complete',len(rows),npaths,flush=True)
def freeze():
 D=J(P/'CAL-phone-receipt.json');assert D['observer_protocol_sha']==sha(P/'observer-protocol.json')
 rr=D['rows'];v=[dict(tdt=t,phone=m,**counts(rr,t,m))for t in GRID if t is not None for m in (-8,-4,-2,0,2,4,8,12)];v.append(dict(tdt=None,phone=None,**counts(rr,None,None)))
 ok=[x for x in v if x['false_unrelated']==0 and x['false_suffix']<=math.floor(.05*x['n_suffix'])and x['wrong']+x['mislocated']<=math.floor(.05*x['n_pos'])]
 best=max(ok,key=lambda x:(x['hit'],float('inf')if x['tdt']is None else x['tdt'],float('inf')if x['phone']is None else x['phone']))
 (P/'phone-frozen.json').write_text(json.dumps(dict(observer_protocol_sha=D['observer_protocol_sha'],cal_receipt_sha=sha(P/'CAL-phone-receipt.json'),best=best,curves=v),indent=2)+'\n');print(best)
def report():
 F=J(P/'phone-frozen.json');assert F['observer_protocol_sha']==sha(P/'observer-protocol.json')and F['cal_receipt_sha']==sha(P/'CAL-phone-receipt.json');out={}
 for s in ('CAL','CHECK'):
  D=J(P/(s+'-phone-receipt.json'));assert D['tdt_receipt_sha']==sha(P/(s+'-receipt.json'))and D['observer_protocol_sha']==F['observer_protocol_sha'];g=collections.defaultdict(list)
  for r in D['rows']:
   for k in ('all',r['root'],r['condition'],'family'+str(r['family'])):g[k].append(r)
  out[s]=dict(actual=D['actual'],ctc_paths=D['ctc_paths'],metrics={k:dict(**counts(v,F['best']['tdt'],F['best']['phone']),valid_phone=sum(r['phone_margin']is not None for r in v))for k,v in g.items()});print(s,out[s]['metrics']['all'])
 (P/'phone-aggregate.json').write_text(json.dumps(dict(scope='Independent offline native phone mass on TDT-selected windows, frozen CAL, not full open posterior or product acceptance.',best=F['best'],splits=out),indent=2)+'\n')
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 elif sys.argv[1]=='report':report()
 else:run(sys.argv[1])
