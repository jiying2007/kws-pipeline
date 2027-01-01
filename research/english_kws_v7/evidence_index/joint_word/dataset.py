"""Freeze TRAIN/CHECK manifests from independent ordinary synthetic render boards."""
import json,hashlib
from pathlib import Path
import numpy as np
from joint import query
from features import extract
P=Path(__file__).resolve().parent;R=P.parent
def J(p):return json.loads(p.read_text())
def H(x):return hashlib.sha256(x.tobytes()).hexdigest()
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    X={};rows=[];families={};pcm={};sources={}
    for split,folder in [('TRAIN',R/'v1335_juncture'),('TRAIN',R/'v1336_causal_aux'),('CHECK',P)]:
        d=J(folder/'board.json');z=folder/'audio.npz'
        if sha(z)!=d['archive_sha']:raise ValueError('archive')
        A=np.load(z);f={v['family']:v for v in J(folder/'design.json')['families'] if v['kind']=='extension'}
        sources[folder.name]=d['archive_sha']
        for k,v in f.items():
            fam=folder.name+'|'+str(k);base,extended=v['phones'];suffix=extended[len(base):]
            families[fam]=dict(split=split,words=v['words'],phones=v['phones'],suffix=suffix,queries=[query(p,suffix,i).tolist()for i,p in enumerate(v['phones'])])
        for r in d['rows']:
            if r['kind']!='extension':continue
            fam=folder.name+'|'+str(r['family']);v=families[fam];x=A[r['key']]
            if H(x)!=r['pcm_sha']:raise ValueError('pcm')
            views=[(r['condition'],x)]
            if split=='TRAIN' and r['condition']=='white5':
                c=A[str(r['i'])+':clean'];views.append(('white10',np.rint(c.astype(float)+(x.astype(float)-c.astype(float))*10**(-.25)).astype(np.int16)))
            # True adjacent repetition is not forced into a discrete ownership label.
            ambiguous=bool(r['onset']==1 and len(v['suffix'])==1)
            for condition,y in views:
                key=folder.name+'|'+str(r['i'])+'|'+condition;fbank=extract(y);X[key]=fbank
                rows.append(dict(key=key,family=fam,split=split,source=r['source'],root=r['root'],carrier=r['carrier'],role=r['role'],onset=r['onset'],ambiguous=ambiguous,condition=condition,span=r['body_interval'],feature_sha=H(fbank),pcm_sha=H(y),frames=len(fbank)))
    tr=[r for r in rows if r['split']=='TRAIN'];ch=[r for r in rows if r['split']=='CHECK']
    assert len(tr)==576 and len(ch)==192
    assert not ({r['source']for r in tr}&{r['source']for r in ch})
    assert not ({r['pcm_sha']for r in tr}&{r['pcm_sha']for r in ch})
    assert not ({w for k,v in families.items()if v['split']=='TRAIN'for w in v['words']}&{w for k,v in families.items()if v['split']=='CHECK'for w in v['words']})
    z=np.concatenate([X[r['key']]for r in tr]);fp=P/'features.npz';np.savez_compressed(fp,**X)
    (P/'manifest.json').write_text(json.dumps(dict(rows=rows,families=families,archive_sha=sha(fp),train_mean=z.mean(0).tolist(),train_scale=np.maximum(z.std(0),1e-4).tolist(),source_archives=sources),indent=2)+'\n')
    print('fbank',len(rows),len(z),'trainframes')
if __name__=='__main__':main()
