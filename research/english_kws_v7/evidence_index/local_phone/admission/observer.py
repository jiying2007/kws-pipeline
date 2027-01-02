"""Pinned free unprompted lexical observer for all new frozen CHECK PCM."""
from pathlib import Path
import sys,json,re,hashlib,numpy as np,sherpa_onnx
P=Path(__file__).resolve().parent;A=P.parent/'v1353_alignment'/'assets'
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def main():
 global P;outdir=P;mode=sys.argv[1];P=P.parent/"v1362_sequence/train" if mode=="old" else P/("train2" if mode=="replenish" else "train")
 m=J(A/'meta.json')
 if m['sha']!='c71fb9dd741f3f98f5149db796c59affd29341f3'or m['cardData']['license']!='cc-by-4.0':raise ValueError('model')
 files={}
 for name in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
  p=A/name;v=next(r for r in m['siblings']if r['rfilename']==name);h=sha(p)
  if p.stat().st_size!=v['size']or ('lfs'in v and h!=v['lfs']['sha256'])or ('lfs'not in v and hashlib.sha1(b'blob '+str(v['size']).encode()+b'\0'+p.read_bytes()).hexdigest()!=v['blobId']):raise ValueError('asset')
  files[name]=h
 model=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=2,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu')
 d=J(P/'check-manifest.json');f=P/'check-audio.npz'
 if sha(f)!=d['audio_sha']:raise ValueError('PCM archive')
 z=np.load(f);out=[]
 for r in d['rows']:
  x=z[r['pcm_key']]
  if H(x)!=r['pcm_sha']:raise ValueError('PCM')
  s=model.create_stream();s.accept_waveform(16000,x.astype(np.float32)/32768);model.decode_stream(s);v=s.result;words=re.findall('[a-z]+',v.text.lower());exp=r['words'][r['role']];fo=r['words'][1-r['role']]
  out.append(dict(key=r['pcm_key'],pair=r['pair'],root=r['root'],role=r['role'],condition=r['condition'],expected=exp,foil=fo,decoded=v.text,expected_only=exp in words and fo not in words,foil_present=fo in words,pcm_sha=H(x)))
  if len(out)%24==0:print(len(out),flush=True)
 (outdir/(mode+'-observer-receipt.json')).write_text(json.dumps(dict(actual=len(out),assets=files,rows=out),separators=(',',':'))+'\n');print('done',len(out),flush=True)
if __name__=='__main__':main()
