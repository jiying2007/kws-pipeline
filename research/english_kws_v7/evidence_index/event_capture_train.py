"""Balanced complete-role groups, both physical offsets, two independently generated noise conditions."""
import sys,json,hashlib,collections,time
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';V3=P.parent/'v1273_fusion'
B=R/'KWS-V1268-Teacher-Adaptation-Noise-Location';D=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input';Q=R/'KWS-V1254-Qualified-Context-Corpus-Teacher/v1254_corpus'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from zipa_frontend import fbank_native
from event_noise import variants
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x): (P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
r=J(B/'train-receipt.json')['rows'];Z=np.load(B/'train-pcm.npz');split=J(D/'train-freeze.json');assert not set(split['train'])&set(split['internal_val']);F=J(V3/'route-freeze.json')
look={}
for root in J(Q/'design.json')['sources']['train']:
 for a in J(Q/root/'report.json')['rows']:look[a['sha']]=a
g=collections.defaultdict(list)
for si in F['layout']:
 i=int(si);assert i in split['train'];a=look.get(r[i]['clean_sha'])
 if a is not None and r[i]['support']:g[(r[i]['source'],a['group'])].append((i,a))
groups=[]
for (src,group),l in sorted(g.items()):
 if sorted(a['role']for i,a in l)!=[0,1,2,3]:continue
 l=sorted(l,key=lambda x:x[1]['role']);assert all(a['paths']==l[0][1]['paths']and a['band']==l[0][1]['band']and a['lane']==l[0][1]['lane']for _,a in l)
 groups.append(dict(group=group,source=src,root=src.split('-')[0],lane=l[0][1]['lane'],band=l[0][1]['band'],ids=[i for i,a in l],paths=l[0][1]['paths']))
assert len(groups)==24 and len({i for a in groups for i in a['ids']})==96
scope=dict(base='de9138332ab5aa97658e7654a9a643164bf0206d',teacher=sha(V2/'large.pth'),train_receipt_sha=sha(B/'train-receipt.json'),split_sha=sha(D/'train-freeze.json'),groups=groups,wide_ids=[int(i) for i in F['layout'] if r[int(i)]['kind']=='wide'],cuts=[0,160],tags=['clean','noise1','noise2'],noise_seed='SHA256 original clean PCM + V1276 salt; independent sample noise, same recipe per role; physical renderer SNR; shared clean/noise scale.',scope='Only qualified complete source-specific four-role TRAIN groups, both exact renderer cuts for every role. No target or hold fitting. Two independent artificial noise conditions with exact shared clean scaling. Baseline ordinary CAL numeric floor used as fixed event objective, no CAL rows.')
save('capture-freeze.json',scope)
G=load_large(V2/'large.pth');L=G.encoder.encoders[5];cap={}
def capture(mod,args,kw):
 mask=kw['src_key_padding_mask'];assert len(args)==1 and kw['chunk_size']==-1 and kw['feature_mask']==1. and kw['attn_mask'] is None and not mask.any()
 cap.update(entry=args[0].detach().clone(),mask=mask.detach().clone())
he=L.register_forward_pre_hook(capture,with_kwargs=True);hf=G.encoder.downsample_output.register_forward_pre_hook(lambda m,a:cap.update(fused=a[0].detach().clone()))
arrays={};pcms={};rows=[];nfw=0;par=0.;t0=time.monotonic()
with torch.no_grad():
 for group in groups:
  for i in group['ids']:
   a=look[r[i]['clean_sha']];p=Z[f'{i}|clean'];assert h(p)==r[i]['clean_new_pcm_sha']and len(p)==a['samples'];lo,end=a['render_start'],a['render_end']
   seed=int.from_bytes(hashlib.sha256(('v1276|'+r[i]['clean_new_pcm_sha']).encode()).digest()[:8],'little');waves,rc=variants(p,lo,end,seed)
   for off in (0,160):
    stop=min(len(p),end+16*off)
    for tag,w in waves.items():
     cut=w[lo:stop];f=torch.tensor(fbank_native(cut)[None]);y,n=G(f,torch.tensor([f.shape[1]]));nfw+=1;x=cap['entry'];z=cap['fused'];mask=cap['mask'];assert tuple(mask.shape)==(1,(len(x)+1)//2)and len(x)==len(z)==int(n[0])
     y2=G.ctc_output(G.encoder.downsample_output(z).permute(1,0,2));par=max(par,float((y2-y).abs().max()));assert par==0.
     key=f'{i}|{off}|{tag}';arrays[key+'|entry']=x.numpy();arrays[key+'|fused']=z.numpy();pcms[key]=cut
     rows.append(dict(i=i,offset=off,tag=tag,pcm_sha=h(cut),entry_sha=h(x.numpy()),fused_sha=h(z.numpy()),mask_shape=list(mask.shape),mask_sha=h(mask.numpy()),noise=rc))
   if len(rows)%96==0:print('capture',len(rows),flush=True)
hf.remove();he.remove()
np.savez_compressed(P/'event-train-cache.npz',**arrays);np.savez_compressed(P/'event-train-pcm.npz',**pcms)
save('capture-receipt.json',dict(rows=rows,encoder_forward=nfw,head_noop_forward=nfw,head_noop_parity=par,cache_sha=sha(P/'event-train-cache.npz'),pcm_sha=sha(P/'event-train-pcm.npz'),seconds=time.monotonic()-t0))
print('done',nfw,flush=True)
