"""Exposed mechanism only. Reuse exact scored greedy path if same reconstructed word.
No threshold fit, no candidate promotion, no new forward.
"""
import json,collections
from pathlib import Path
from gate import event,located,J,sha
P=Path(__file__).resolve().parent
tokens={int(s.rsplit(' ',1)[1]):s.rsplit(' ',1)[0]for s in (P.parent/'v1320_grounded/assets/tdt/tokens.txt').read_text().splitlines()}
def main():
 F=J(P/'frozen-cal.json');out={}
 for split in ('CAL','CHECK'):
  D=J(P/(split+'-receipt.json'));assert F['protocol_sha']==D['protocol_sha'];groups=collections.defaultdict(list)
  for r in D['rows']:
   h=event(r,'greedy',None)=='hit';base=event(r,'competition',F['arms']['competition']['threshold']);best={};alt=0;altown=0;own_found=False;own_path_equal=False
   for g in r['grid']:
    ft=''.join(tokens[i]for i in g['free_ids']).replace('▁',' ').strip();m=g['masses'].copy()
    if ft in m:
     different=g['free_ids']!=D['paths'][ft]
     alt+=different
     if ft==r['body']:own_found=True;own_path_equal|=not different;altown+=different
     m[ft]=max(m[ft],g['free_mass'])
    for q,v in m.items():
     den=max([g['empty']]+[x for w,x in m.items()if w!=q]+([g['free_mass']]if g['free_ids']and ft!=q else []));score=v-den
     if q not in best or score>best[q]['score']:best[q]=dict(score=score,window=g['window'])
   # Identical already frozen threshold; exposed retrospective only.
   rr=dict(r,top={'competition':best});new=event(rr,'competition',F['arms']['competition']['threshold']);o=dict(own=r['kind']=='pos',greedy_hit=h,base=base,alt=new,own_free_window=own_found,own_free_equal=own_path_equal,own_alt_windows=altown,alt_windows=alt)
   for k in ('all',r['condition'],'family'+str(r['family'])):groups[k].append(o)
  out[split]={k:dict(n=len(v),greedy_hit=sum(x['greedy_hit']for x in v),base_hits=sum(x['base']=='hit'for x in v),base_wrong=sum(x['base']=='wrong'for x in v),base_false=sum(x['base']=='false'for x in v),alt_hits=sum(x['alt']=='hit'for x in v),alt_wrong=sum(x['alt']=='wrong'for x in v),alt_false=sum(x['alt']=='false'for x in v),greedy_hit_base_miss=sum(x['greedy_hit']and x['base']!='hit'for x in v),greedy_hit_base_miss_no_own_window=sum(x['greedy_hit']and x['base']!='hit'and not x['own_free_window']for x in v),greedy_hit_base_miss_alt_window=sum(x['greedy_hit']and x['base']!='hit'and x['own_alt_windows']>0 for x in v),origins_any_alternate=sum(x['alt_windows']>0 for x in v))for k,v in groups.items()}
 (P/'tokenization-aggregate.json').write_text(json.dumps(dict(scope='Postexposure diagnostic only: max of fixed and exact native free tokenization of identical lexical text; threshold0 unchanged, not frozen validation or candidate promotion.',splits=out),indent=2)+'\n')
 print({k:v['all']for k,v in out.items()})
if __name__=='__main__':main()
