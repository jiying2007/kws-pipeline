"""Provider-independent original PCM WAV intake, no synthesis/ASR calls.
Metadata and waveform quality checks establish neither pronunciation nor admission.
"""
import hashlib,wave,math
from pathlib import Path
import numpy as np

def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def inspect_wav(path):
    p=Path(path)
    if p.is_symlink()or not p.is_file():raise ValueError('expected regular original file')
    with wave.open(str(p),'rb')as w:
        rate=w.getframerate();channels=w.getnchannels();width=w.getsampwidth();frames=w.getnframes()
        if channels!=1 or width!=2 or not 8000<=rate<=48000 or frames<=0 or w.getcomptype()!='NONE':raise ValueError('expected mono PCM16 WAV')
        raw=w.readframes(frames)
        if len(raw)!=frames*2:raise ValueError('truncated PCM')
    x=np.frombuffer(raw,'<i2').astype(np.float64);rms=float(np.sqrt(np.mean(x*x))/32768)
    n=max(1,rate//100);a=x[:len(x)//n*n].reshape(-1,n)if len(x)>=n else x[None]
    act=np.sqrt(np.mean(a*a,axis=1))/32768
    # Phase-independent exact silence/level QC, not VAD or phonetic truth.
    return dict(raw_sha256=sha256(p),pcm_sha256=hashlib.sha256(rate.to_bytes(4,'little')+raw).hexdigest(),sample_rate=rate,samples=frames,duration=frames/rate,rms_dbfs=20*math.log10(max(rms,1e-12)),peak_dbfs=20*math.log10(max(float(np.max(abs(x)))/32768,1e-12)),clipped=int(np.sum((x>=32767)|(x<=-32768))),active_fraction=float(np.mean(act>=10**(-55/20))),bytes=p.stat().st_size)

def qualify_quality(metrics):
    """Diagnostic original-audio QC only, independent of recognition and label."""
    reason=[]
    if not .25<=metrics['duration']<=4.:reason.append('DURATION')
    if metrics['rms_dbfs']< -50:reason.append('LOW_RMS')
    if metrics['active_fraction']<.10:reason.append('LOW_ACTIVITY')
    if metrics['clipped']>0:reason.append('CLIP')
    return reason

def verify_batch(manifest,receipts,root):
    """Exact intended provider and original-file receipt binding.
    Missing output is NOT_RUN; duplicate/low-quality never become training labels.
    """
    req={q['id']:q for q in manifest}
    if len(req)!=len(manifest)or not req:raise ValueError('duplicate or empty job IDs')
    got={}
    for q in receipts:
        i=q.get('id')
        if i not in req or i in got:raise ValueError('unknown or duplicate receipt ID')
        got[i]=q
    base=Path(root).resolve();seen_raw=set();seen_pcm=set();out=[]
    for i,q in req.items():
        if i not in got:
            out.append(dict(id=i,status='NOT_RUN_NO_ORIGINAL_RECEIPT'));continue
        a=got[i];row=dict(id=i,status='REJECTED');why=[]
        if a.get('source')!=q['source'] or not isinstance(a.get('model_id'),str)or not a['model_id'].strip() or not isinstance(a.get('voice_id'),str)or not a['voice_id'].strip():why.append('SOURCE_OR_MODEL_VOICE_RECEIPT')
        try:
            rel=Path(a['file'])
            if rel.is_absolute()or '..'in rel.parts:raise ValueError('unsafe path')
            p=base/rel
            if not p.resolve().is_relative_to(base):raise ValueError('unsafe path')
            m=inspect_wav(p);row['metrics']=m
            if m['raw_sha256']!=a.get('raw_sha256'):why.append('BYTE_HASH')
            if m['raw_sha256']in seen_raw or m['pcm_sha256']in seen_pcm:why.append('DUPLICATE_PCM')
            seen_raw.add(m['raw_sha256']);seen_pcm.add(m['pcm_sha256']);why.extend(qualify_quality(m))
        except (KeyError,ValueError,OSError,wave.Error,EOFError):
            why.append('PCM_READ_OR_FORMAT')
        row['reasons']=why;row['status']='QC_ONLY_PASS'if not why else'REJECTED'
        out.append(row)
    return out
