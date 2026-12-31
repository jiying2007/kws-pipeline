"""Pinned Sherpa 1.13.8 NeMo/TDT feature contract and native ONNX readout."""
import hashlib,json,time
from pathlib import Path
import numpy as np,onnxruntime as ort,kaldi_native_fbank as knf
P=Path(__file__).resolve().parent;R=P.parent;A=R/'v1320_grounded/assets/tdt'
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def fbank(pcm):
 if pcm.ndim!=1 or pcm.dtype!=np.int16:raise ValueError('PCM contract')
 assert knf.__version__=='1.22.3'
 o=knf.FbankOptions();o.frame_opts.dither=0.;o.frame_opts.snip_edges=False;o.frame_opts.remove_dc_offset=False;o.frame_opts.window_type='povey';o.frame_opts.preemph_coeff=.97;o.frame_opts.samp_freq=16000;o.frame_opts.frame_shift_ms=10;o.frame_opts.frame_length_ms=25
 o.mel_opts.low_freq=0.;o.mel_opts.high_freq=-400.;o.mel_opts.num_bins=128;o.mel_opts.is_librosa=True
 f=knf.OnlineFbank(o);f.accept_waveform(16000,pcm.astype(np.float32)/32768.);f.input_finished()
 x=np.stack([np.asarray(f.get_frame(i),dtype=np.float32)for i in range(f.num_frames_ready)])
 # Sherpa 1.13.8 population variance, centered before squaring, +1e-5 outside sqrt.
 mu=x.mean(0,keepdims=True);z=x-mu;sd=np.sqrt((z*z).mean(0,keepdims=True));out=z/(sd+np.float32(1e-5))
 if out.shape!=(f.num_frames_ready,128)or not np.isfinite(out).all():raise ValueError('fbank')
 return out
class NativeTDT:
 def __init__(self,threads=3,decode=True):
  d=json.load(open(A/'meta.json'));assert d['sha']=='c71fb9dd741f3f98f5149db796c59affd29341f3'
  for f in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
   p=A/f;r=next(x for x in d['siblings']if x['rfilename']==f);assert p.stat().st_size==r['size'];assert sha(p)==r['lfs']['sha256']if 'lfs'in r else hashlib.sha1(b'blob '+str(r['size']).encode()+b'\0'+p.read_bytes()).hexdigest()==r['blobId']
  def session(f):
   o=ort.SessionOptions();o.intra_op_num_threads=threads;o.inter_op_num_threads=1
   return ort.InferenceSession(str(A/f),o,providers=['CPUExecutionProvider'])
  self.e=session('encoder.int8.onnx')
  meta=self.e.get_modelmeta().custom_metadata_map;assert meta['feat_dim']=='128'and meta['subsampling_factor']=='8'and meta['normalize_type']=='per_feature'
  self.tokens={int(s.rsplit(' ',1)[1]):s.rsplit(' ',1)[0]for s in (A/'tokens.txt').read_text().splitlines()}
  self.blank=len(self.tokens)-1;assert self.tokens[self.blank]=='<blk>'and self.blank==1024
  if decode:self.d=session('decoder.int8.onnx');self.j=session('joiner.int8.onnx')
 def encode(self,pcm):
  f=fbank(pcm);a,n=self.e.run(None,dict(audio_signal=f.T[None].copy(),length=np.array([len(f)],np.int64)));L=int(n.reshape(-1)[0]);assert a.shape[:2]==(1,1024)and 0<L<=a.shape[-1];h=a[0,:,:L].T.copy();assert np.isfinite(h).all()
  return h,dict(fbank_frames=len(f),encoded_frames=L,encoder_raw_frames=int(a.shape[-1]),feature_sha=H(f),encoded_sha=H(h))
 def _dec(self,t,state):
  y=self.d.run(None,{'targets':np.array([[t]],np.int32),'target_length':np.array([1],np.int32),self.d.get_inputs()[2].name:state[0],self.d.get_inputs()[3].name:state[1]})
  return y[0],(y[2],y[3])
 def decode(self,h):
  state0=np.zeros((2,1,640),np.float32);d,st=self._dec(self.blank,(state0,state0.copy()));t=0;symbols=0;tokens=[];ts=[];ds=[];calls=0
  while t<len(h):
   a=self.j.run(None,dict(encoder_outputs=h[t][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1);calls+=1
   assert len(a)==len(self.tokens)+5
   y=int(a[:len(self.tokens)].argmax());skip=int(a[len(self.tokens):].argmax())
   if y!=self.blank:
    tokens.append(y);ts.append(t);ds.append(skip);d,st=self._dec(y,st);symbols+=1
   if skip>0:symbols=0
   if symbols>=5 or (y==self.blank and skip==0):symbols=0;skip=1
   t+=skip
  return dict(tokens=[self.tokens[i]for i in tokens],token_ids=tokens,frame_indices=ts,durations=ds,decoded=''.join(self.tokens[i]for i in tokens).replace('▁',' ').strip(),joiner_calls=calls)
