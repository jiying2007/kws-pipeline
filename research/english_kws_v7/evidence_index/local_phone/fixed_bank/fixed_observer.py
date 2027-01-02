"""Unprompted clean TDT full utterance observation; independent lexical proxy, not phonetic truth."""
from pathlib import Path
import sys,json,re,hashlib,numpy as np,sherpa_onnx
P=Path(__file__).resolve().parent;A=P.parent/'v1353_alignment/assets'
from fixed_prepare import J,sha,H
def pins():
 m=J(A/'meta.json');assert m['sha']=='c71fb9dd741f3f98f5149db796c59affd29341f3'and m['cardData']['license']=='cc-by-4.0'
 files={}
 for n in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
  p=A/n;v=next(r for r in m['siblings']if r['rfilename']==n);h=sha(p);assert p.stat().st_size==v['size'];assert h==v['lfs']['sha256']if 'lfs'in v else hashlib.sha1(b'blob '+str(v['size']).encode()+b'\0'+p.read_bytes()).hexdigest()==v['blobId'];files[n]=h
 return files
def main():
 files=pins();d=J(P/'manifest.json');f=P/'audio.npz';assert sha(f)==d['audio_sha'];z=np.load(f)
 model=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=2,sample_rate=16000,feature_dim=128,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu')
 out=[]
 for r in d['rows']:
  if r['condition']!='clean':continue
  y=z[r['pcm_key']];assert H(y)==r['pcm_sha'];s=model.create_stream();s.accept_waveform(16000,y.astype(np.float32)/32768);model.decode_stream(s);txt=s.result.text;w=re.findall('[a-z]+',txt.lower());body=r['body'].split();n=sum(w[i:i+len(body)]==body for i in range(len(w)-len(body)+1))
  target=[sum(w[i:i+2]==a.split()for i in range(len(w)-1))for a in ('green light','blue moon')]
  expected=[int(r['label']==0),int(r['label']==1)];admit=r['qualified'] and n==1 and target==expected
  out.append(dict(key=r['key'],root=r['root'],split=r['split'],label=r['label'],stratum=r['stratum'],body=r['body'],native=r['qualified'],body_exact=n==1,observed_targets=target,admitted=admit,decoded=txt,pcm_sha=r['pcm_sha']))
  if len(out)%27==0:print(len(out),flush=True)
 (P/'observer-receipt.json').write_text(json.dumps(dict(rows=out,assets=files,actual=len(out)),separators=(',',':'))+'\n')
if __name__=='__main__':main()
