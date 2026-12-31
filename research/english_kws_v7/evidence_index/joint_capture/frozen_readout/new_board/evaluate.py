"""New ordinary board: frozen four readouts, no fit; detect raw shorter-phone prefix on longer-word clips separately."""
import json,hashlib,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1321_sequence'))
from student import collapse,sequence_matches
sys.path.insert(0,str(R/'v1322_readout'))
from train import edit
from summarize import stat
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 b=J(P/'board.json');d=J(P/'design.json');Z=np.load(P/'features.npz');feat=J(P/'feature-receipt.json');assert sha(P/'features.npz')==feat['archive_sha'];F={r['key']:r for r in feat['rows']}
 result={}
 rec=J(R/'v1322_readout/readout-receipt.json')
 for arm,a in rec['results'].items():
  p=R/'v1322_readout'/(arm+'-model.pt');assert sha(p)==a['model_sha']
  c=torch.load(p,weights_only=False);idx={x:i for i,x in enumerate(c['vocab'])};m=nn.Linear(len(c['mu']),len(idx));m.load_state_dict(c['state']);m.eval()
  def path(p):return [idx[x.rstrip('012')]for x in p]
  rows=[];post={}
  with torch.inference_mode():
   for r in b['rows']:
    k=r['key'];x=Z['new:'+k+'|'+arm];assert H(x)==F[k]['feature_sha'][arm] and r['pcm_sha']==F[k]['pcm_sha']
    l=m(torch.from_numpy((x-c['mu'])/c['sd'])).log_softmax(-1);pr=l.numpy();pp=collapse(pr.argmax(1));tr=[x[0]for x in pp];y=path(r['phones']);body=path(r['parts'][r['body_index']]);foil=path(d['families'][r['family']]['phones'][1-r['role']])
    parts=r['parts'];alt=path(sum(parts[:r['body_index']]+[d['families'][r['family']]['phones'][1-r['role']]]+parts[r['body_index']+1:],[]))
    loss=lambda q:float(nn.functional.ctc_loss(l[:,None],torch.tensor(q),torch.tensor([len(l)]),torch.tensor([len(q)]),blank=0,reduction='sum'))
    own=sequence_matches(pp,body);other=sequence_matches(pp,foil)
    short=sequence_matches(pp,body[:-1])if r['family']==3 else []
    rows.append(dict(key=k,pair=r['pair'],condition=r['condition'],root=r['root'],role=r['role'],family=r['family'],covered=r['covered'],unique=len(own)==1 and not other,body=len(own),foil=len(other),exact=tr==y,edits=edit(tr,y),ref=len(y),relative=loss(y)<loss(alt),short_prefix_occurrences=len(short),pcm_sha=r['pcm_sha'],posterior_sha=H(pr)))
    post[k]=pr
  np.savez_compressed(P/(arm+'-post.npz'),**post)
  result[arm]=rows
 aggregate={}
 for arm,rows in result.items():
  aggregate[arm]={}
  for cond in ('clean','5dB'):
   rr=[r for r in rows if r['condition']==cond]
   zz={str(c):stat([r for r in rr if r['covered']==c])for c in (True,False)}
   zz['all']=stat(rr)
   zz['longer']=dict(n=sum(r['family']==3 for r in rr),shorter_raw_prefix=sum(bool(r['short_prefix_occurrences'])for r in rr if r['family']==3),correct_longer_unique=sum(r['unique']for r in rr if r['family']==3))
   aggregate[arm][cond]=zz
 (P/'readout-new-receipt.json').write_text(json.dumps(dict(rows=result,models={k:a['model_sha']for k,a in rec['results'].items()},scope='New manufactured ordinary words relative to specified V1320/1321 boards only. Nominal coverage not randomized, multiple lexical and contrast differences. Shared phone prefixes not causally distinguishable before divergence; full offline sequence substring is not a live event.'),indent=2)+'\n')
 (P/'readout-new-aggregate.json').write_text(json.dumps(dict(arms=aggregate,feature_forwards=feat['actual']+1,n_distinct=feat['actual'],scope='Offline whole-input diagnostic. No product test, no live latency, no true final blind set. Shorter raw prefix counts not false alarms.'),indent=2)+'\n')
 print(json.dumps({a:{c:[z[c]['all']['unique'],z[c]['True']['unique'],z[c]['False']['unique'],z[c]['longer']]for c in z}for a,z in aggregate.items()},indent=2),flush=True)
if __name__=='__main__':main()
