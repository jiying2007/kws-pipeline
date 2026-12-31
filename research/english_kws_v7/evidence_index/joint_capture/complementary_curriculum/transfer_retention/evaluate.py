"""Read-only replay of exposed voice/carrier transfer board under V1323 heads."""
import collections, hashlib,json,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent; R=P.parent; V=R/'v1322_readout'; C=R/'v1323_curriculum'; T=R/'v1321_transfer_pilot'
sys.path.insert(0,str(R/'v1321_sequence'))
from student import collapse,sequence_matches
J=lambda p:json.loads(p.read_text())
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 torch.set_num_threads(2)
 f=J(V/'feature-receipt.json'); z=np.load(V/'features.npz')
 if sha(V/'features.npz')!=f['archive_sha']:raise ValueError('feature cache drift')
 rows=[r for r in J(T/'board.json')['rows'] if r['arm']=='original']
 if len(rows)!=96:raise ValueError('transfer rows drift')
 frames={r['key']:r for r in f['rows'] if r['split']=='transfer'}
 families={r['family']:r for r in J(T/'design.json')['families']}
 heads=J(C/'receipt.json')['results']; old=J(V/'readout-receipt.json')['results']
 allresults={}; allrows={}
 for arm in ('w2v_hidden6','w2v_hidden12'):
  for variant in ('frozen','base','A','B','Aplus','Bplus'):
   label=arm+'-'+variant; file=C/(label+'-model.pt')
   if sha(file)!=heads[label]['model_sha']:raise ValueError('model drift')
   ck=torch.load(file,weights_only=False); orig=torch.load(V/(arm+'-model.pt'),weights_only=False)
   if not np.array_equal(ck['mu'],orig['mu']) or not np.array_equal(ck['sd'],orig['sd']) or ck['vocab']!=orig['vocab']:raise ValueError('normalization/vocabulary mismatch')
   m=nn.Linear(len(ck['mu']),len(ck['vocab']));m.load_state_dict(ck['state']);m.eval()
   idx={v:i for i,v in enumerate(ck['vocab'])}; path=lambda q:[idx[x.rstrip('012')] for x in q]
   vals=[]; oldrows={r['key']:r for r in old[arm]['rows']['transfer']}
   with torch.inference_mode():
    for r in rows:
     k=r['key']; a=z['transfer:'+k+'|'+arm]; fr=frames[k]
     if H(a)!=fr['feature_sha'][arm] or r['pcm_sha']!=fr['pcm_sha']:raise ValueError('row drift')
     lp=m(torch.from_numpy((a-ck['mu'])/ck['sd'])).log_softmax(-1)
     p=lp.numpy(); seq=collapse(p.argmax(1)); y=path(r['parts'][r['body_index']]); foil=path(families[r['family']]['phones'][1-r['role']])
     b=sequence_matches(seq,y);c=sequence_matches(seq,foil)
     unique=len(b)==1 and not c
     if variant=='frozen' and (unique!=oldrows[k]['unique'] or H(p)!=oldrows[k]['post_sha']):raise ValueError('frozen replay mismatch')
     vals.append(dict(key=k,condition=r['condition'],root=r['root'],family=r['family'],pair=r['pair'],role=r['role'],voice_new=r['voice_new'],carrier_new=r['carrier_new'],unique=unique,foil=bool(c),post_sha=H(p)))
   results={}
   for condition in ('clean','5dB'):
    for voice,carrier in ((False,False),(True,False),(False,True),(True,True)):
     q=[v for v in vals if v['condition']==condition and v['voice_new']==voice and v['carrier_new']==carrier]
     groups=collections.defaultdict(list)
     for v in q:groups[v['pair']].append(v)
     if len(q)!=12 or any(len(g)!=2 or {v['role'] for v in g}!={0,1} for g in groups.values()):raise ValueError('incomplete factorial cell')
     results[f'{condition}|{int(voice)}|{int(carrier)}']=dict(n=len(q),unique=sum(v['unique'] for v in q),foil=sum(v['foil'] for v in q),complete=sum(all(v['unique'] for v in g) for g in groups.values()),pairs=len(groups))
   allresults[label]=results;allrows[label]=vals
   print(label,[(v['unique'],v['complete'],v['foil']) for v in results.values()],flush=True)
 out=dict(base='8f9ad9cb90f85a428551ba76838f606d60079ba3',scope='Exposed V1321 voice/carrier transfer; no new lexical families, fitting, interpolation, physical event or V3 acceptance. Same frozen feature hashes and original normalization. Frozen posterior hash parity against V1322.',evaluations=sum(map(len,allrows.values())),results=allresults)
 (P/'aggregate.json').write_text(json.dumps(out,indent=2)+'\n');(P/'receipt.json').write_text(json.dumps(allrows,indent=2)+'\n')
if __name__=='__main__':main()
