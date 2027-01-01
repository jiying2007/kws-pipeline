"""Frozen training-only matched-position teacher audit; no threshold fitting.
Broader bands are diagnostics, not revised admission. Same teacher, not truth."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1342_unknown_alignment'
sys.path.insert(0,str(R/'v1277_joint'));from timit_contract import phones
J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
VOWELS=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
NUISANCE=('[PAD]','[UNK]','bcl','dcl','gcl','kcl','pcl','tcl','h#','pau','epi','|')
def main():
 d=J(B/'manifest.json');rr={r['key']:r for r in d['rows']};t=J(B/'teacher.json');a=B/'teacher-post.npz';V=J(R/'v1277_joint/timit/vocab.json')
 if sha(a)!=t['posterior_archive_sha']:raise ValueError('archive')
 Z=np.load(a);nom=J(B/'alignment-audit.json');qmap={r['key']:r for r in nom['rows']};lookup={v:k for k,v in V.items()};VP={V[v]for v in ('aa','ae','ah','ao','aw','ax','ay','eh','er','ey','ih','iy','ow','oy','uh','uw')};speech=set(V.values())-{V[x]for x in NUISANCE};rows=[]
 for tr in t['rows']:
  r=rr[tr['key']];post=Z[r['key']]
  if H(post)!=tr['post_sha'] or r['split']!='TRAIN' or r['condition']!='clean':raise ValueError('row')
  if qmap[r['key']]['reason']=='unqualified':continue
  s,e=r['body_span'];p=r['parts'][tr['body_index']];mark=[m for m in r['marks']if m[0]>=s-1e-5 and m[1]<=e+1e-5]
  if len(mark)!=len(p):raise ValueError('marks')
  clock=200+320*np.arange(len(post));q=np.exp(post)
  for i,((lo,hi,_),name,token) in enumerate(zip(mark,p,phones(p))):
   c=V[token];vowel=name.rstrip('012')in VOWELS;comp=sorted((VP if vowel else speech-VP)-{c})
   bands={};band0=(clock>=s-1280)&(clock<e+1280)&(clock>=lo-1280)&(clock<hi+1280)
   for label,pad in (('native',0),('80',1280),('160',2560),('240',3840)):
    ids=np.flatnonzero((clock>=max(s-pad,lo-pad))&(clock<min(e+pad,hi+pad)))
    if not len(ids):bands[label]=None;continue
    j=int(ids[np.argmax(q[ids,c])]);best=int(comp[np.argmax(q[j,comp])]);k=int(comp[np.argmax(q[np.ix_(ids,comp)].max(0))]);peak=float(q[j,c]);comp_peak=float(q[ids,k].max());signed=float((clock[j]-(lo+hi)/2)/16)
    bands[label]=dict(expected=peak,at_peak_comp=lookup[best],at_peak_comp_p=float(q[j,best]),comp_peak=comp_peak,comp_token=lookup[k],expected_rank=int(1+np.count_nonzero(q[j,comp]>peak)),nonblank_share=float(peak/max(1e-30,q[j,sorted(speech)].sum())),signed_ms=signed,inside_original=bool(band0[j]),peak_inside_nominal=bool(lo<=clock[j]<hi))
   rows.append(dict(key=r['key'],pair=r['pair'],root=r['root'],source=r['source'],position=i,phone=name,teacher_token=token,kind='vowel'if vowel else 'consonant',stress=name[-1]if name[-1]in'012'else '-',left=p[i-1]if i else 'BOUNDARY',right=p[i+1]if i+1<len(p)else 'BOUNDARY',bands=bands))
 def summarize(rs):
  out=collections.Counter();out['positions']=len(rs);conf=collections.Counter();vals=[]
  for r in rs:
   b=r['bands']['80']
   if b is None:out['80_no_frame']+=1;continue
   weak=b['expected']<.2;out['80weak']+=int(weak);out['80_expected_wins_same_frame']+=int(b['expected']>b['at_peak_comp_p']);out['80_expected_wins_independent_peak']+=int(b['expected']>b['comp_peak']);out['80_peak_inside_nominal']+=int(b['peak_inside_nominal']);vals.append(b['signed_ms'])
   if weak:conf[b['comp_token']]+=1
   for lab in ('160','240'):
    x=r['bands'][lab];out[lab+'_rescue']+=int(weak and x is not None and x['expected']>=.2);out[lab+'_rescue_outside_original']+=int(weak and x is not None and x['expected']>=.2 and not x['inside_original'])
  return dict(counts=out,weak_competitors=conf,median_signed_ms=float(np.median(vals))if vals else None)
 pairs=collections.defaultdict(dict)
 for r in rows:pairs[(r['pair'],r['position'],r['phone'])][r['root']]=r
 matched=[v for v in pairs.values()if set(v)=={'kitten','piper'}]
 groups={root+'|'+kind:summarize([r for r in rows if r['root']==root and r['kind']==kind])for root in ('piper','kitten')for kind in ('vowel','consonant')}
 matched_groups={root+'|'+kind:summarize([v[root]for v in matched if v[root]['kind']==kind])for root in ('piper','kitten')for kind in ('vowel','consonant')}
 by_phone={root+'|'+name:summarize([r for r in rows if r['root']==root and r['phone'].rstrip('012')==name])for root in ('piper','kitten')for name in sorted(VOWELS)}
 by_stress={root+'|'+stress:summarize([v[root]for v in matched if v[root]['kind']=='vowel'and v[root]['stress']==stress])for root in ('piper','kitten')for stress in ('0','1','2')}
 paired=collections.defaultdict(collections.Counter)
 for v in matched:
  a,b=v['piper'],v['kitten'];k=a['kind'];x,y=a['bands']['80'],b['bands']['80']
  if x is None or y is None:continue
  paired[k]['p'+str(int(x['expected']>=.2))+'k'+str(int(y['expected']>=.2))]+=1
  if a['kind']=='vowel'and x['expected']>=.2 and y['expected']<.2:
   for lab in ('160','240'):
    z=b['bands'][lab];paired[k]['discordant_kitten_rescue_'+lab]+=int(z is not None and z['expected']>=.2)
 result=dict(scope='TRAIN only, same offline observer; widening not authorized gate, no new fitting; no pronunciation inference',source_sha=sha(B/'teacher-post.npz'),groups=groups,matched_groups=matched_groups,matched_positions=len(matched),paired=paired,by_phone=by_phone,by_stress=by_stress)
 (P/'aggregate.json').write_text(json.dumps(result,indent=2)+'\n');(P/'receipt.json').write_text(json.dumps(rows,separators=(',',':'))+'\n');print(json.dumps(dict(groups=groups,matched_groups=matched_groups,paired=paired,by_stress=by_stress),indent=2))
if __name__=='__main__':main()
