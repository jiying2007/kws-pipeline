"""Pinned Parakeet free recognition, all fixed CHECK rows; predeclared carrier-0
body crop and equal-length earlier carrier control, no scoring filters."""
from pathlib import Path
import json,hashlib,re,collections
import numpy as np,sherpa_onnx
P=Path(__file__).resolve().parent;B=P.parent/'v1352_local_phone';A=P/'assets'
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def crops(y,r):
    if r['span'] is None:return None
    a,b=[int(round(z+r['mark_offset']))for z in r['span']]
    a=max(0,a-1280);b=min(len(y),b+1280);n=b-a
    # Same exact duration, prior segment ending 10ms before crop; no partial controls.
    e=a-160;s=e-n
    if n<=0 or s<0:return None
    return np.pad(y[a:b],(3200,3200)),np.pad(y[s:e],(3200,3200)),(a,b,s,e)
def main():
    d=J(B/'manifest.json');f=B/'check-audio.npz';Z=np.load(f)
    if sha(f)!=d['sources']['check']:raise ValueError('archive')
    m=J(A/'meta.json')
    if m['sha']!='c71fb9dd741f3f98f5149db796c59affd29341f3' or m['cardData']['license']!='cc-by-4.0':raise ValueError('provenance')
    files={}
    for name in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
        p=A/name;v=next(r for r in m['siblings']if r['rfilename']==name);h=sha(p)
        if p.stat().st_size!=v['size'] or ('lfs'in v and h!=v['lfs']['sha256']) or ('lfs'not in v and hashlib.sha1(b'blob '+str(v['size']).encode()+b'\0'+p.read_bytes()).hexdigest()!=v['blobId']):raise ValueError('asset')
        files[name]=h
    model=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=2,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu')
    out=[];actual=0
    for r in d['rows']:
        if r['split']!='CHECK':continue
        y=Z[r['pcm_key']]
        if H(y)!=r['pcm_sha']:raise ValueError('PCM')
        views=[('intact',y)];geom=None
        if r['carrier']==0:
            c=crops(y,r)
            if c is not None:
                x,z,geom=c;views.extend([('body',x),('prior_sham',z)])
        for mode,x in views:
            s=model.create_stream();s.accept_waveform(16000,x.astype(np.float32)/32768);model.decode_stream(s);v=s.result;actual+=1
            w=re.findall('[a-z]+',v.text.lower());exp=r['words'][r['role']];foil=r['words'][1-r['role']]
            out.append(dict(key=r['pcm_key'],pair=r['pair'],role=r['role'],root=r['root'],condition=r['condition'],mode=mode,expected=exp,foil=foil,decoded=v.text,expected_only=exp in w and foil not in w,foil_present=foil in w,tokens=list(v.tokens),timestamps=list(v.timestamps),durations=list(v.durations),pcm_sha=H(x),crop=geom,carrier=r['carrier'],qualified=r['qualified']))
        if actual%16<3:print(actual,flush=True)
    (P/'observer-receipt.json').write_text(json.dumps(dict(actual=actual,assets=files,rows=out),separators=(',',':'))+'\n')
    print('done',actual,flush=True)
if __name__=='__main__':main()
