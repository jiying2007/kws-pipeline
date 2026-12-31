"""Check nominal phonetic body against actual Piper frontend and direct Kitten paired token difference."""
import json,collections,re
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.load(open(p))
IPA={'V':'v','B':'b','EH':'ɛ','N':'n','T':'t','R':'ɹ','M':'m','AH':'ʌ','G':'ɡ','OW':'oʊ','L':'l','S':'s','SH':'ʃ','IY':'iː','D':'d'}
def body_text(r):
 return ''.join(IPA[p.rstrip('012')]for p in r['parts'][r['body_index']])
def main():
 out={}
 for d in (P,R/'v1323_tail_support'):
  p=J(d/'piper-renders.json')['rows'];k=J(d/'kitten-renders.json')['rows'];mismatch=[]
  for r in p:
   got=r['symbols'].split(' ')[r['body_index']];got=got.replace('ˈ','').replace('ˌ','').replace('ɫ','l')
   if got!=body_text(r):mismatch.append(dict(i=r['i'],actual=got,expected=body_text(r)))
  g=collections.defaultdict(list)
  for r in k:g[r['family'],r['source'],r['carrier']].append(r)
  diffs=[]
  for pair,rs in g.items():
   assert len(rs)==2
   ids=[r['ids'] for r in rs];a,b=ids
   n=sum(x!=y for x,y in zip(a,b)) if len(a)==len(b)else -1
   diffs.append(n)
  out[d.name]=dict(piper_rows=len(p),piper_body_match=len(p)-len(mismatch),piper_mismatch=mismatch,kitten_pairs=len(g),kitten_exact_one_token=sum(n==1 for n in diffs),kitten_different_token_count_hist=dict(collections.Counter(diffs)))
 print(out)
 (P/'frontend-receipt.json').write_text(json.dumps(dict(scope='Frontend symbol and ID parity only; nominal acoustic pronunciation not established.',results=out),indent=2)+'\n')
if __name__=='__main__':main()
