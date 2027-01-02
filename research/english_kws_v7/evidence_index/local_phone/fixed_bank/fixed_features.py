"""Identical fixed PCM crop for compact pre-softmax and pinned TDT encoder.
TDT is bidirectional within available crop; no full-utterance future frames."""
import sys,time,json,hashlib,collections,os
from pathlib import Path
P=Path(__file__).resolve().parent;B=P.parent/'v1373_factorial';sys.path[:0]=[str(P/'deps'),str(B)]
import numpy as np,torch,onnxruntime as ort,kaldi_native_fbank as knf
from train_margin import load_init,extract
from fixed_prepare import J,sha,H
from fixed_observer import pins,A
WINDOW=25600;CADENCE=5120
def crop(y,end):
 """Samples exactly before release end; zero pad only before the stream start."""
 assert 0<end<=len(y);a=y[max(0,end-WINDOW):end];return np.pad(a,(WINDOW-len(a),0))
def fbank(y):
 o=knf.FbankOptions();o.frame_opts.dither=0;o.frame_opts.remove_dc_offset=False;o.frame_opts.window_type='hann';o.mel_opts.low_freq=0;o.mel_opts.num_bins=128;o.mel_opts.is_librosa=True
 f=knf.OnlineFbank(o);f.accept_waveform(16000,(y.astype(np.float32)/32768).tolist())
 x=np.stack([np.asarray(f.get_frame(i),np.float32)for i in range(f.num_frames_ready)])
 x=(x-x.mean(0,keepdims=True))/(x.std(0,ddof=1,keepdims=True)+1e-5);return x
def pool(h,bins=8):
 n=len(h);assert n>=bins
 return np.stack([h[i*n//bins:(i+1)*n//bins].mean(0)for i in range(bins)]).astype(np.float32)
class Encoders:
 def __init__(self):
  self.files=pins();o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
  self.tdt=ort.InferenceSession(str(A/'encoder.int8.onnx'),o,providers=['CPUExecutionProvider']);meta=self.tdt.get_modelmeta().custom_metadata_map;assert meta['feat_dim']=='128'and meta['normalize_type']=='per_feature'and meta['subsampling_factor']=='8'
  net,mu,sd,_=load_init();net=net.trunk.eval();f=B/'sequence_ax-model.pt';assert sha(f)==J(B/'sequence_ax-fit.json')['sha'];net.load_state_dict(torch.load(f,weights_only=True));self.compact=net;self.mu=mu;self.sd=sd;self.compact_sha=sha(f)
 def compact_batch(self,x):
  t=np.stack([(extract(y)-self.mu)/self.sd for y in x])
  with torch.no_grad():_,h=self.compact(torch.tensor(t),return_hidden=True)
  return [pool(v)for v in h.numpy()]
 def tdt_batch(self,x):
  a=np.stack([fbank(y)for y in x]);z,l=self.tdt.run(None,{'audio_signal':np.ascontiguousarray(a.transpose(0,2,1)), 'length':np.full(len(a),a.shape[1],np.int64)})
  return [pool(z[i,:,:int(l[i])].T)for i in range(len(a))]
def board():
 d=J(P/'manifest.json');f=P/'audio.npz';assert sha(f)==d['audio_sha'];a=np.load(f);return d['rows'],a
def plans():
 rows,Z=board();v=[];data={}
 for r in rows:
  y=Z[r['pcm_key']];assert H(y)==r['pcm_sha']
  if r['span'] is None:continue
  lo,hi=[int(round(t+r['mark_offset']))for t in r['span']];end=min(len(y),hi+1280);valid=end-WINDOW<=lo
  k='oracle|'+r['pcm_key'];v.append(dict(key=k,mode='oracle',origin=r['key'],split=r['split'],root=r['root'],condition=r['condition'],label=r['label'],stratum=r['stratum'],source=r['source'],ctx=r['ctx'],native=r['qualified'],end=end,body_start=lo,body_end=hi,whole_support=valid));data[k]=crop(y,end)
 # Fixed actual full streams using preselected medial ctx=1, every class included. No oracle endpoints.
 streams=[]
 for sp in ('CAL','LOCKED'):
  for rt in ('piper','kitten','flite'):
   for co in ('clean','white5'):
    rr=[r for r in rows if(r['split'],r['root'],r['condition'],r['ctx'])==(sp,rt,co,1)];assert len(rr)==9
    rng=np.random.default_rng(1377);rr=[rr[i]for i in rng.permutation(len(rr))];a=[];off=0;truth=[];nom=[];unknown=0
    for r in rr:
     y=Z[r['pcm_key']];assert H(y)==r['pcm_sha'];a.append(y)
     # nominal canonical paths across clip joins, conservative;
     nom.extend(x.rstrip('012')for q in r['parts']for x in q)
     if r['label']>=0:
      if r['span']is None:unknown+=1
      else:truth.append([r['label'],*[off+int(round(z+r['mark_offset']))for z in r['span']],bool(r['qualified'])])
     off+=len(y)
    bank=J(P/'selection.json')['bank'];hits=[sum(list(q)==nom[i:i+len(q)]for i in range(len(nom)-len(q)+1))for q in bank];assert hits==[1,1],hits
    y=np.concatenate(a);key='|'.join((sp,rt,co));s=dict(stream=key,split=sp,root=rt,condition=co,seconds=len(y)/16000,truth=truth,unknown=unknown,pcm_sha=H(y),origins=[r['key']for r in rr])
    streams.append(s)
    for end in range(CADENCE,len(y)+1,CADENCE):
     k='release|'+key+'|'+str(end);data[k]=crop(y,end);v.append(dict(key=k,mode='release',stream=key,split=sp,root=rt,condition=co,end=end,whole_support=True))
 return v,data,streams
def main():
 part=int(sys.argv[1]);parts=int(sys.argv[2]);torch.set_num_threads(1);torch.set_num_interop_threads(1);v,data,streams=plans();v=v[part::parts];e=Encoders();t0=time.monotonic();o={};c={};par=np.stack([data[r['key']]for r in v[:2]])
 a=e.tdt_batch(par);b=[e.tdt_batch(par[i:i+1])[0]for i in range(2)];diff=max(float(np.max(abs(x-y)))for x,y in zip(a,b));print('TDT batch vs singleton',diff,flush=True)
 # Always run singleton: dynamic INT8 batch effects measured on earlier attempt.
 for at,r in enumerate(v):
  x=data[r['key']][None];aa=e.compact_batch(x)[0];bb=e.tdt_batch(x)[0];r['crop_sha']=H(x[0]);r['compact_sha']=H(aa);r['tdt_sha']=H(bb);c[r['key']]=aa;o[r['key']]=bb
  if (at+1)%64==0 or at+1==len(v):
   print('features',at+1,len(v),round(time.monotonic()-t0,2),flush=True)
   # Write resumable chunk receipts, no whole-board cache loss.
   a=P/f'compact-{part}-{at+1}.npz';b=P/f'tdt-{part}-{at+1}.npz';np.savez_compressed(a,**c);np.savez_compressed(b,**o)
   (P/f'chunk-{part}-{at+1}.json').write_text(json.dumps(dict(rows=v[at+1-len(c):at+1],compact_archive_sha=sha(a),tdt_archive_sha=sha(b)),separators=(',',':'))+'\n');c={};o={}
 k=v[0]['key'];x=data[k];u=e.compact_batch(x[None])[0];w=e.tdt_batch(x[None])[0];chunk=J(P/f'chunk-{part}-{min(64,len(v))}.json');cc=np.load(P/f'compact-{part}-{min(64,len(v))}.npz');oo=np.load(P/f'tdt-{part}-{min(64,len(v))}.npz');d1=float(np.max(abs(u-cc[k])));d2=float(np.max(abs(w-oo[k])))
 meta=dict(part=part,parts=parts,n=len(v),streams=streams,compact_model_sha=e.compact_sha,teacher_assets=e.files,batch=1,batch_single_diff=diff,prefix_replay_diff=[d1,d2],window_samples=WINDOW,cadence_samples=CADENCE,seconds=time.monotonic()-t0)
 (P/f'feature-part-{part}.json').write_text(json.dumps(meta,separators=(',',':'))+'\n');print('done',len(v),meta['seconds'],flush=True)
if __name__=='__main__':main()
