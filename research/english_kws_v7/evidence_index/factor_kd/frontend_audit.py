import json,collections
from pathlib import Path
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text())
IPA={'V':'v','B':'b','EH':'ɛ','N':'n','T':'t','R':'ɹ','M':'m','AH':'ʌ','G':'ɡ','OW':'oʊ','L':'l','S':'s','SH':'ʃ','IY':'iː','D':'d','P':'p','ER':'ɚɹ','IH':'ɪ','Z':'z','EY':'eɪ','UW':'uː'}
def expected(r):
 return ''.join('ə' if p=='AH0' else IPA[p.rstrip('012')] for p in r['parts'][r['body_index']])
def main():
 p=J(P/'piper-renders.json')['rows'];k=J(P/'kitten-renders.json')['rows'];mismatch=[]; counts=collections.Counter()
 for r in p:
  got=r['symbols'].split(' ')[r['body_index']].replace('ˈ','').replace('ˌ','').replace('ɫ','l').replace('ᵻ','ɪ')
  if got!=expected(r):mismatch.append(dict(i=r['i'],family=r['family'],actual=got,expected=expected(r)))
  else:counts[str(r['family'])]+=1
 g=collections.defaultdict(list)
 for r in k:g[r['family'],r['source'],r['carrier']].append(r)
 diffs=[]
 for pair,rs in g.items():
  assert len(rs)==2
  a,b=[r['ids']for r in rs];diffs.append(sum(x!=y for x,y in zip(a,b))if len(a)==len(b)else -1)
 out=dict(piper_rows=len(p),piper_body_match=len(p)-len(mismatch),piper_matches_by_family=dict(counts),mismatch=mismatch,kitten_pairs=len(g),kitten_exact_one_token=sum(n==1 for n in diffs),scope='Frontend convention only, AH0 schwa, ER0 rhotic schwa+rhotic approximant and ᵻ normalized to IH. Not independent acoustic truth.')
 (P/'frontend-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
