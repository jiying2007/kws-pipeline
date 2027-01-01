"""Frozen, unprompted TDT on CAL (not LOCKED); strict spelling audit, no training filters."""
from pathlib import Path
import sys,json,hashlib,re,collections
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1320_grounded/deps'))
import sherpa_onnx
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def main():
    d=J(P/'manifest.json');a=P/'audio.npz'
    if sha(a)!=d['audio_sha']:raise ValueError('archive')
    Z=np.load(a);A=R/'v1320_grounded/assets/tdt';m=J(A/'meta.json')
    if m['sha']!='c71fb9dd741f3f98f5149db796c59affd29341f3'or m['cardData']['license']!='cc-by-4.0':raise ValueError('model provenance')
    for name in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
        p=A/name;v=next(r for r in m['siblings']if r['rfilename']==name)
        if p.stat().st_size!=v['size']:raise ValueError('size')
        if 'lfs'in v:
            if sha(p)!=v['lfs']['sha256']:raise ValueError('model')
        elif hashlib.sha1(b'blob '+str(v['size']).encode()+b'\0'+p.read_bytes()).hexdigest()!=v['blobId']:raise ValueError('tokens')
    model=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=2,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu')
    out=collections.defaultdict(collections.Counter);rec=[];cache={}
    def decode(x):
        k=H(x)
        if k in cache:return cache[k]
        s=model.create_stream();s.accept_waveform(16000,x.astype(np.float32)/32768);model.decode_stream(s);cache[k]=s.result.text;return cache[k]
    for r in d['rows']:
        if r['split']!='CAL':continue
        x=Z[r['key']]
        if H(x)!=r['pcm_sha']:raise ValueError('PCM')
        views=[(r['mode'],x)]
        if r['mode']=='splice':
            s,e=r['span'];views.append(('isolated',np.pad(x[s:e],(3200,3200))))
        for mode,y in views:
            sentence=decode(y);w=re.findall('[a-z]+',sentence.lower());exp=r['words'][r['role']];foil=r['words'][1-r['role']];g=out[r['root']+'|'+mode];g['rows']+=1;g['expected_only']+=int(exp in w and foil not in w);g['foil']+=int(foil in w);g['both']+=int(exp in w and foil in w)
            rec.append(dict(key=r['key'],mode=mode,pcm_sha=H(y),expected=exp,foil=foil,decode=sentence,expected_only=exp in w and foil not in w))
        if len(rec)%24==0:print(len(rec),len(cache),flush=True)
    (P/'observer-aggregate.json').write_text(json.dumps(dict(scope='CAL strict unprompted TDT spelling; no LOCKED, no phone truth or training filter; seam duplicate only decoded once',actual_inferences=len(cache),logical_rows=len(rec),model_sha=sha(A/'encoder.int8.onnx'),groups=out),indent=2)+'\n')
    (P/'observer-receipt.json').write_text(json.dumps(rec,separators=(',',':'))+'\n')
    print(dict(out),flush=True)
if __name__=='__main__':main()
