import hashlib,json,itertools
from pathlib import Path
import numpy as np
from paired_bias import summarize
R=Path(__file__).resolve().parent; P=R.parent/'v1317_new_roots'
J=lambda p:json.loads(p.read_text())
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
SHA=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
board=J(P/'board.json')['rows'];result={};allrows=[]
for model in ('mbfa','latin'):
    rec=J(P/(model+'-receipt.json'));p=P/(model+'-post.npz')
    assert SHA(p)==rec['archive_sha']
    z=np.load(p);tokens=rec['tokens']; V,B,S=tokens.index('v'),tokens.index('b'),tokens.index('SIL')
    groups={}
    for r,t in zip(board,rec['rows'],strict=True):
        assert r['key']==t['key']
        logits=z[r['key']+'|logits'];assert H(logits)==t['logits_sha']
        assert H(z[r['key']+'|hidden'])==t['hidden_sha']
        if r['contrast']!='VB':continue
        s=float(logits[V])-float(logits[B])
        assert abs(s*(1 if r['role']==0 else -1)-t['relative'])<2e-6
        k=(r['root'],r['family'],r['source'],r['carrier'],r['condition'],r['center'])
        a=groups.setdefault(k,{})
        assert r['role'] not in a
        a[r['role']]=(s, float(logits[B])-float(np.max(np.delete(logits,B))),float(logits[B])-float(logits[S]))
    pairs=[]
    for k,a in groups.items():
        assert set(a)=={0,1}
        root,family,source,carrier,cond,center=k
        pairs.append(dict(model=model,root=root,family=family,source=source,carrier=carrier,condition=cond,center=center,v=a[0][0],b=a[1][0],b_vs_all=a[1][1],b_vs_sil=a[1][2]))
    assert len(pairs)==192
    allrows+=pairs
    for root,cond,center,fam in itertools.product(('all','kitten','piper'),('clean','10dB','5dB'),('native','calibrated'),('all',0,1,2,3)):
        q=[r for r in pairs if (root=='all' or r['root']==root) and r['condition']==cond and r['center']==center and (fam=='all' or fam==r['family'])]
        if q:result['|'.join(map(str,(model,root,cond,center,fam)))]=summarize(q)
    z.close()
out=dict(scope="V1317 exposed label-mark windows, identical existing release protocol, no new observations, no fitting. Pair members may have different physical centers. Positive delta is not proof of deployable calibration.",base="96d08a93137705b318d02888c623e5d04530ae2a",pair_rows=len(allrows),aggregate=result)
(R/'result.json').write_text(json.dumps(out,indent=2)+'\n')
(R/'pair-rows.json').write_text(json.dumps(allrows,indent=2)+'\n')
for k,a in result.items():
    if '|all|' in k and k.endswith('|all'):
        print(k,a)
