"""No-fit comparison of W2V layer-6/12 teacher support by identical sample row."""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context'
sys.path.insert(0,str(R/'v1324_sequence_bins'))
from sequence_mass_bins import partition
J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
ARMS=('w2v_hidden6-frozen','w2v_hidden12-frozen','w2v_hidden12-full')
def support(row):
    return row['unique'] and not row['foil'] and row['ref']>=.1 and row['conditional']>=.9
def paired_stats(rows):
    pairs=collections.defaultdict(list)
    for r in rows:pairs[r['pair']].append(r)
    if any(len(g)!=2 or {r['role']for r in g}!={0,1}for g in pairs.values()):raise ValueError("incomplete pair")
    return dict(n=len(rows),unique=sum(r['unique']for r in rows),foil=sum(bool(r['foil'])for r in rows),foreign=sum(r['foreign']for r in rows),exact=sum(r['exact']for r in rows),relative=sum(r['relative']for r in rows),ref_ge_10=sum(r['ref']>=.1 for r in rows),robust_support=sum(support(r)for r in rows),ref_median=float(np.median([r['ref']for r in rows])),pairs=len(pairs),complete=sum(all(r['unique']for r in g)for g in pairs.values()),support_pairs=sum(all(support(r)for r in g)for g in pairs.values()))
def compare(a,b):
    if len(a)!=len(b) or any((x['key'],x['pair'],x['role'])!=(y['key'],y['pair'],y['role'])for x,y in zip(a,b)):raise ValueError('join drift')
    return dict(n=len(a),a_only_unique=sum(x['unique'] and not y['unique']for x,y in zip(a,b)),b_only_unique=sum(y['unique'] and not x['unique']for x,y in zip(a,b)),a_only_support=sum(support(x)and not support(y)for x,y in zip(a,b)),b_only_support=sum(support(y)and not support(x)for x,y in zip(a,b)),a_new_foil=sum(bool(x['foil'])and not y['foil']for x,y in zip(a,b)),b_new_foil=sum(bool(y['foil'])and not x['foil']for x,y in zip(a,b)),a_new_foreign=sum(x['foreign']>0 and y['foreign']==0 for x,y in zip(a,b)),b_new_foreign=sum(y['foreign']>0 and x['foreign']==0 for x,y in zip(a,b)))
def main():
    torch.set_num_threads(1)
    rec=J(C/'receipt.json')['results'];vocab=torch.load(C/'w2v_hidden12-frozen-model.pt',weights_only=False)['vocab'];ids={a:i for i,a in enumerate(vocab)}
    path=lambda p:tuple(ids[x.rstrip('012')]for x in p)
    rows=[]
    for folder,split in [(R/'v1320_grounded','base'),(R/'v1321_transfer_pilot','transfer'),(C,'control')]:
        fam={r['family']:r for r in J(folder/'design.json')['families']}
        for r in J(folder/'board.json')['rows']:
            if r['arm']!='original' or (folder==C and r['split']!='control'):continue
            parts=r['parts'];i=r['body_index'];ref=path(r['phones']);foil=path(sum(parts[:i]+[fam[r['family']]['phones'][1-r['role']]]+parts[i+1:],[]))
            if len(ref)!=len(foil) or sum(a!=b for a,b in zip(ref,foil))!=1:raise ValueError('pair contract')
            rows.append((split,r,ref,foil))
    if len(rows)!=352:raise ValueError(f'rows {len(rows)}')
    rr={a:{}for a in ARMS};stats={};detail={}
    for a in ARMS:
        mod=C/(a+'-model.pt')
        if sha(mod)!=rec[a]['model_sha'] or torch.load(mod,weights_only=False)['vocab']!=vocab:raise ValueError('model drift')
        cache=np.load(C/(a+'-post.npz'));lookup={(s,r['key']):r for s in ('base','transfer','control')for r in rec[a]['rows'][s]}
        for s,r,ref,foil in rows:
            key=r['key'];old=lookup[s,key];p=cache[s+':'+key]
            if H(p)!=old['post_sha'] or any(old[k]!=r[k]for k in ('condition','pair','role','family','root')):raise ValueError('cache/row drift')
            if a==ARMS[0]:detail[s,key]=p.shape
            elif p.shape!=detail[s,key]:raise ValueError('grid drift')
            b=partition(p,ref,foil)
            if (b['log_ref']>b['log_foil'])!=old['relative']:raise ValueError('rank parity')
            b['foil_mass']=b.pop('foil');row=dict(key=key,pair=r['pair'],role=r['role'],root=r['root'],unique=old['unique'],foil=old['foil'],foreign=old['foreign'],exact=old['exact'],relative=old['relative'],**b)
            rr[a].setdefault(s+'|'+r['condition'],[]).append(row)
        stats[a]={k:paired_stats(v)for k,v in rr[a].items()}
    comparison={b:{k:compare(rr[ARMS[0]][k],rr[b][k])for k in rr[ARMS[0]]}for b in ARMS[1:]}
    aggregate=dict(base='0441af4b0084504dd9ee797cb3f34199c0b3afc2',scope='Exposed ordinary base TRAIN, transfer and control dev only. Full transcript probability vs greedy body identity; offline bidirectional frozen posteriors, no live voting, fit, or V3 event acceptance. Support gate descriptive only: unique body, no foil, reference mass >=.1, conditional >=.9. Foreign counts refer to prior nominal absent held queries, not an exhaustive open-set test.',evaluations=len(rows)*len(ARMS),arms=stats,comparisons=comparison)
    (P/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    (P/'receipt.json').write_text(json.dumps(rr,indent=2)+'\n')
    print(json.dumps(aggregate,indent=2),flush=True)
if __name__=='__main__':main()
