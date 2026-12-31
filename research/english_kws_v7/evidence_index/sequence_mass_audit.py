"""Read only existing target-free TRAIN/dev posteriors; no held selection or fit."""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from sequence_mass_bins import partition
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context'
J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
    torch.set_num_threads(1)
    rec=J(C/'receipt.json')['results']
    vocab=torch.load(C/'w2v_hidden12-frozen-model.pt',weights_only=False)['vocab']
    ids={a:i for i,a in enumerate(vocab)}
    path=lambda p:tuple(ids[x.rstrip('012')] for x in p)
    rows=[]
    for folder,splits in [(R/'v1320_grounded',('base',)),(C,('onset','full','control'))]:
        fam={r['family']:r for r in J(folder/'design.json')['families']}
        for r in J(folder/'board.json')['rows']:
            if r['arm']!='original':continue
            split='base' if folder!=C else r['split']
            if split not in splits:continue
            parts=r['parts'];i=r['body_index'];ref=path(r['phones']);foil=path(sum(parts[:i]+[fam[r['family']]['phones'][1-r['role']]]+parts[i+1:],[]))
            if len(ref)!=len(foil) or sum(a!=b for a,b in zip(ref,foil))!=1:raise ValueError('pair contract')
            rows.append((split,r,ref,foil))
    if len(rows)!=384:raise ValueError(f'row count {len(rows)}')
    result={};detail={}
    for arm in ('w2v_hidden12-frozen','w2v_hidden12-full','w2v_hidden12-full_kd'):
        if sha(C/(arm+'-model.pt'))!=rec[arm]['model_sha']:raise ValueError('model drift')
        cache=np.load(C/(arm+'-post.npz'));lookup={(s,r['key']):r for s in ('base','onset','full','control')for r in rec[arm]['rows'][s]}
        group=collections.defaultdict(list);rr=[]
        for s,r,ref,foil in rows:
            key=r['key'];p=cache[s+':'+key];old=lookup[s,key]
            if H(p)!=old['post_sha']:raise ValueError('cache drift')
            b=partition(p,ref,foil)
            if (b['log_ref']>b['log_foil'])!=old['relative']:raise ValueError('rank parity')
            entry=dict(split=s,condition=r['condition'],key=key,pair=r['pair'],role=r['role'],**b)
            rr.append(entry);group[s+'|'+r['condition']].append(entry)
        def stats(g):
            a=np.array([x['ref']for x in g]);c=np.array([x['conditional']for x in g]);o=np.array([x['other']for x in g])
            return dict(n=len(g),relative=int(sum(x['log_ref']>x['log_foil']for x in g)),conditional_ge_90=int(sum(c>=.9)),ref_ge_01=int(sum(a>=.01)),ref_ge_10=int(sum(a>=.1)),ref_ge_50=int(sum(a>=.5)),ref_gt_other=int(sum(a>o)),ref_ge_10_and_conditional_ge_90=int(sum((a>=.1)&(c>=.9))),ref_median=float(np.median(a)),other_median=float(np.median(o)),conditional_median=float(np.median(c)))
        result[arm]={k:stats(g)for k,g in sorted(group.items())}
        detail[arm]=rr;print(arm,result[arm],flush=True)
    (P/'aggregate.json').write_text(json.dumps(dict(base='0441af4b0084504dd9ee797cb3f34199c0b3afc2',scope='Exact disjoint whole-transcript CTC reference, foil and other. Exposed ordinary synthetic base/onset/full/control; no held selection, retraining, streaming or FAR. Probability is model path mass, not calibrated confidence.',evaluations=len(rows)*len(result),arms=result),indent=2)+'\n')
    (P/'receipt.json').write_text(json.dumps(detail,indent=2)+'\n')
if __name__=='__main__':main()
