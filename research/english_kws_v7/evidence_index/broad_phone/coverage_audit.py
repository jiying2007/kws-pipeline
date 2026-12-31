from pathlib import Path
import json,sys
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_vocab_migration'));from manifest_coverage import coverage
J=lambda p:json.load(open(p));d=J(P/'design.json');base=J(R/'v1320_grounded/design.json')['rows'];out={}
for a in ('broad','shared','mixed'):
 t=base+[r for r in d['rows']if r['split']in (('broad','shared')if a=='mixed'else(a,))]
 out[a]={}
 for s in ('held_broad','held_shared','held_broad_extension','held_shared_extension'):
  h=[r for r in d['rows']if r['split']==s];z=coverage([dict(r,split='train')for r in t]+[dict(r,split='held')for r in h]);out[a][s]=dict(train_total_phones=len(z['train']['all_phones']),train_body_phones=len(z['train']['body_phones']),train_internal_trigrams=z['train']['internal_trigrams'],**z['transfer'])
(P/'coverage-aggregate.json').write_text(json.dumps(dict(scope='Nominal manifest union by arm; mixed samples both curricula equally per update rather than doubling data. No held fit or acoustic truth.',arms=out),indent=2)+'\n');print(out)
