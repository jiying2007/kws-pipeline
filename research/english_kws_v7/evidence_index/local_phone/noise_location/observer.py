"""Actual unprompted frozen teacher for all intervention variants.
Reuse exact V1353 intact receipts, verify PCM; no original decoding repeat."""
from mix import *
import re,sherpa_onnx
A=P.parent/'v1353_alignment'/'assets'
def main():
    m=J(A/'meta.json')
    if m['sha']!='c71fb9dd741f3f98f5149db796c59affd29341f3' or m['cardData']['license']!='cc-by-4.0':raise ValueError('provenance')
    files={}
    for name in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
        p=A/name;v=next(r for r in m['siblings']if r['rfilename']==name);h=sha(p)
        if p.stat().st_size!=v['size']or ('lfs'in v and h!=v['lfs']['sha256'])or ('lfs'not in v and hashlib.sha1(b'blob '+str(v['size']).encode()+b'\0'+p.read_bytes()).hexdigest()!=v['blobId']):raise ValueError('asset')
        files[name]=h
    o=J(P.parent/'v1353_alignment'/'observer-receipt.json')
    if o['assets']!=files:raise ValueError('model mismatch')
    model=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=2,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu')
    out=[];actual=0
    for manifest,audio in [('manifest.json','intervention-audio.npz'),('bands-manifest.json','band-audio.npz')]:
        d=J(P/manifest);f=P/audio
        if sha(f)!=d['audio_sha']:raise ValueError('archive')
        Z=np.load(f)
        for r in d['rows']:
            x=Z[r['key']]
            if H(x)!=r['pcm_sha']:raise ValueError('PCM')
            s=model.create_stream();s.accept_waveform(16000,x.astype(np.float32)/32768);model.decode_stream(s);v=s.result;actual+=1
            words=re.findall('[a-z]+',v.text.lower());exp=r['words'][r['role']];foil=r['words'][1-r['role']]
            out.append(dict(key=r['key'],pair=r['pair'],family=r['family'],role=r['role'],root=r['root'],mode=r['mode'],expected=exp,foil=foil,decoded=v.text,expected_only=exp in words and foil not in words,foil_present=foil in words,pcm_sha=H(x)))
            if actual%16==0:print(actual,flush=True)
    (P/'observer-receipt.json').write_text(json.dumps(dict(actual=actual,assets=files,rows=out),separators=(',',':'))+'\n');print('done',actual,flush=True)
if __name__=='__main__':main()
