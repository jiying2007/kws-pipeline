"""Controlled native-duration region oracle, no tested teacher boundary used."""
import json,hashlib,sys,time,ctypes as C,collections
from pathlib import Path
import numpy as np,onnxruntime as ort
from scipy.signal import resample_poly,lfilter
sys.path[:0]=['v1134/public','v1244_wide','v1265_clock']
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from length_contract import contrastive
from clock_contract import checked_singleton_shape
P=Path('/tmp/v1268_teacher');J=lambda p:json.load(open(p));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();h=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
R=J('v1266_enhance/design.json')['rows'];Q=[r for r in R if r['role']==0];cfg=J('v1063/model/model.json');IPA=J('v1095/plan.json')['phone_map']['ipa'];V={l.rsplit(' ',1)[0]:int(l.rsplit(' ',1)[1])for l in Path('v1134/assets/tokens.txt').read_text().splitlines()};E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True));qp=[[enc(q)for q in a['paths']]for a in Q]
TT={k.removeprefix('teacher|'):v for k,v in J('v1265_clock/prefix-freeze.json')['thresholds'].items()if k.startswith('teacher|')}
L=C.CDLL(str(Path('v1255_stream/libexact.so').resolve()));pr=L.kws_recent_prepare;pr.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p];f=L.kws_ctc_exact_prepared;f.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_double)]
def exact(a,q):
 q=np.array(q,np.uint16);v=C.c_double();assert f(a.ctypes.data,len(a),a.shape[1]-1,q.ctypes.data,len(q),C.byref(v))==0;return v.value
o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1;T=ort.InferenceSession('v1063/model/model.onnx',o,providers=['CPUExecutionProvider']);o2=ort.SessionOptions();o2.intra_op_num_threads=2;o2.inter_op_num_threads=1;M=ort.InferenceSession('v1143/assets/large-int8.onnx',o2,providers=['CPUExecutionProvider']);assert sha('v1143/assets/large-int8.onnx')=='b1e0dd76507e8f851ad13f43f77d1f745f876b6e33c1527f2e2fed9de1f20704'
rng=np.random.default_rng(126810);rows=[];cache={};post={};calls=0;fw=0
float1=lambda x:np.array([x],np.float32)
def mask(n,l,r):
 w=np.zeros(n);w[l:r]=1.;ramp=min(80,(r-l)//2)
 if ramp:w[l:l+ramp]=.5-.5*np.cos(np.pi*(np.arange(ramp)+1)/(ramp+1));w[r-ramp:r]=w[l:l+ramp][::-1]
 return w
F=dict(scope='New actual Little synthetic controls from previously exposed V1266 ordinary phone paths. Same forward supplies native duration and raw waveform SHA. Native model duration grid is NOT independently confirmed acoustic phone boundary; contrast region = first body token + fixed 10ms transition each side. No tested teacher timing. Compare clean/full/inside/outside/energy-nearest equal-width shifted sham; truth noise oracle, not deployable. Same fixed 10dB full noise on nominal crop, exact 0 and 160 ms physical endpoints, old gates.',model_sha=sha('v1063/model/model.onnx'),thresholds=TT,seed=126810)
(P/'location-freeze.json').write_text(json.dumps(F,indent=2)+'\n')
for r in R:
 sy=[];st=[];body_index=1+(len(r['parts'][0])+1 if len(r['parts'])>1 else 0)
 for k,part in enumerate(r['parts']):
  if k:sy.append('<sp>');st.append(0)
  for q in part:
   a=q.rstrip('012');s=int(q[-1])if q[-1].isdigit()else 0;sy.append('ə'if a=='AH'and s==0 else 'ɚ'if a=='ER'and s==0 else IPA[a]);st.append(s)
 sy=['<bos>']+sy+['<eos>'];st=[0]+st+[0];sy=['ɡ'if x=='g'else x for x in sy]
 x,d=T.run(None,dict(tokens=np.array([[cfg['symbols'].index(t)for t in sy]],np.int64),stress=np.array([st],np.int64),voice=np.array([cfg['voices'].index('6097')],np.int64),speed=float1(1),pitch_shift=float1(0),pitch_range=float1(1)))
 d=d[0];assert len(d)==len(sy)and np.all(d>=0)and int(d.sum())*cfg['hop']==x.shape[1];raw=np.clip(np.rint(x[0]*.75*32768),-32768,32767).astype(np.int16);p=np.clip(np.rint(resample_poly(raw.astype(float),2,3)),-32768,32767).astype(np.int16);end=len(p);body0=int(np.floor(d[:body_index].sum()*cfg['hop']*2/3));body1=int(np.ceil(d[:body_index+1].sum()*cfg['hop']*2/3));l=max(0,body0-160);u=min(end,body1+160);assert u>l
 x=np.r_[p.astype(float),np.zeros(2560)];a=x.copy();a[320:]+=.25*x[:-320];a*=10**(-4/20);n=lfilter([1],[1,-.8],rng.normal(size=len(x)));n*=np.sqrt(np.mean(a[:end]**2)/np.mean(n[:end]**2))*10**(-.5);scale=min(1.,32760/max(1.,float(np.max(abs(a+n)))));a*=scale;n*=scale;w=mask(len(a),l,u);width=u-l;ref=float(np.sum((w*n)**2))
 # Deterministic shifted equal-width sham with no overlap and nearest masked noise energy.
 candidates=[]
 for i in range(0,max(0,end-width+1),160):
  if i+width<=l or i>=u:
   m=mask(len(a),i,i+width);candidates.append((abs(float(np.sum((m*n)**2))-ref),i,m))
 sham=min(candidates,key=lambda t:(t[0],t[1]))if candidates else None
 variants={'clean':a,'full':a+n,'inside':a+w*n,'outside':a+(1-w)*n}
 if sham is not None:variants['sham']=a+(1-sham[2])*n
 comp=float(np.max(abs(variants['inside']+variants['outside']-variants['clean']-variants['full'])));assert comp<1e-9
 rec=dict(id=r['i'],group=r['group'],role=r['role'],lane=r['lane'],raw_sha=h(raw),pcm_sha=h(p),durations=d.tolist(),phone=sy[body_index],nominal=[body0,body1],mask=[l,u],sham=None if sham is None else [sham[1],sham[1]+width],region_noise_energy=ref,sham_noise_energy=None if sham is None else float(np.sum((sham[2]*n)**2)),overall_noise_energy=float(np.sum(n[:end]**2)),complement_max=comp,arms={})
 for k,v in variants.items():
  z=np.clip(np.rint(v),-32768,32767).astype(np.int16);cache[str(r['i'])+'|'+k]=z;ans={}
  for off in (0,160):
   clip=z[:end+16*off];fb=fbank_native(clip);lp,ll=M.run(None,dict(x=fb[None],x_lens=np.array([len(fb)],np.int64)));nn=checked_singleton_shape(len(fb),lp.shape,[int(ll[0])]);lp=np.ascontiguousarray(lp[0,:nn],np.float32);a0=np.empty((nn,128),np.float64);assert pr(lp.ctypes.data,*lp.shape,a0.ctypes.data)==0;fw+=1;memo={};sc=[];marg=[]
   for ps in qp:
    vals=[]
    for pp in ps:
     if pp not in memo:memo[pp]=max(exact(a0,pp),exact(a0,(E,)+pp))/len(pp);calls+=2
     vals.append(memo[pp])
    s=contrastive(vals[0],vals[1:]);sc.append(s if np.isfinite(s)else None);m=vals[0]-max(vals[1:]);marg.append(m if np.isfinite(m)else None)
   ans[str(off)]=dict(scores=sc,margin=marg,pcm_sha=h(clip))
   if off==0:post[str(r['i'])+'|'+k]=lp
  rec['arms'][k]=ans
 rows.append(rec)
 if len(rows)%12==0:print('location',len(rows),fw,calls,flush=True)
np.savez_compressed(P/'location-pcm.npz',**cache);np.savez_compressed(P/'location-post.npz',**post);(P/'location-rows.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
out=dict(forwards=fw,tts_forwards=len(rows),paths=calls,rows=len(rows),sham_eligible=sum(r['sham']is not None for r in rows),max_complement_error=max(r['complement_max']for r in rows),scope=F['scope'],pcm_sha=sha(P/'location-pcm.npz'),post_sha=sha(P/'location-post.npz'),rows_sha=sha(P/'location-rows.json'))
(P/'location-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
